"""Generates notebooks/LateGraph_final.ipynb, the Colab notebook that accompanies the final project's blog post.

  python notebooks/make_notebook_final.py            # write the notebook, without outputs
  python notebooks/make_notebook_final.py --bake     # ... and then run every code cell with notebooks/bake_outputs.py
                                                     # (no Jupyter kernel required), store the outputs and write the
                                                     # measured runtime of each section into section 0

The notebook mirrors the blog post. It runs small versions of most experiments on Wikipedia (TGN in PyG, the two ways of
evaluating the memory, exact repair and the step index, the leak after deleting interactions and users, plain versus
bit-exact versus block-invariant repair, repeated requests, the memory-free DyGFormer baseline, late events, the
contractive cell and exact explanations), and then redraws every figure and key number of the blog from the saved
results. Code used by several sections sits in lategraph/notebook_helpers.py, which keeps the cells short.

Every cell is a template: {{Name}} stands for a number of the blog post taken from report/numbers.json
(scripts/make_numbers_final.py) or report/numbers2.json (scripts/make_numbers_final2.py), {{P.Name}} for a parameter
of this notebook (the code uses the same value), and {{CFG.Name}} for a setting of the blog's runs, read from their
saved result files. No number is typed by hand.
"""
import argparse
import datetime
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "LateGraph_final.ipynb"
RES = REPO / "results"

# ------------------------------------------------------------------------------------------------ quotable numbers
N = {**json.load(open(REPO / "report" / "numbers.json")), **json.load(open(REPO / "report" / "numbers2.json"))}

# notebook parameters, used by the code cells and quoted by the text cells, so the two can never disagree
P = dict(THREADS=2,           # torch threads (2 on a Colab CPU)
         BQ=200,              # events per test step (as in PyG's TGN evaluation and the blog)
         EPOCHS=3,            # training epochs for the TGNs trained in the notebook
         STEP_TRIALS=30,      # random single-event deletions timed in Section 5
         SHADOWS_PAIRS=16,    # shadow streams for the interaction-level audit (Section 6)
         K_USERS=300,         # users in each group of the user-level audit (Section 6)
         SHADOWS_USERS=32,    # and its number of shadow streams
         BLOCK=64,            # block size of the block-invariant memory (calls padded to a multiple; Section 7)
         BLOCK_TRIALS=12,     # deletions of one user, and of many users together, in Section 7 ...
         USERS_PER_TRIAL=50,  # ... each with this many users
         STEP_REPS=5,         # timed passes per mode when measuring normal processing (Section 7)
         R=4,                 # number of deletion requests in Section 8
         K_REP=200,           # users in each group in Section 8
         SHADOWS_REP=8,       # and its number of shadow streams
         N_NEG=100,           # random negatives per query when timing a batch of scores (Section 9)
         TIMING_BATCHES=3,    # number of scoring batches timed in Section 9
         DYG_BATCHES=100,     # training batches of the brief DyGFormer training run (Section 9)
         STREAM_STEPS=40,     # test steps evaluated with late events (Section 10)
         BOUND_TRIALS=10,     # eps-repair trials on the contractive TGN (Section 11)
         N_EXPLAIN=100,       # predictions explained in Section 11, at most ...
         EXPLAIN_EVENTS=20)   # ... each by deleting the user's last this-many events

# settings of the blog's runs, taken from their saved result files
def _result(*parts):
    """Load a saved result file from results/."""
    return json.load(open(RES.joinpath(*parts)))


_train = _result("training", "tgn_wikipedia_s0.json")
_users = _result("lira_users", "lira_users_wikipedia_s0.json")
_rep = _result("lira_users_rep", "lira_users_wikipedia_s0_R8.json")
_seeds = [int(N[f"Seeds{d}"]) for d in ("Wiki", "Reddit", "Mooc", "Lastfm", "Review")]
_kinds = {trial["kind"] for trial in _result("blockinv", "blockinv_wikipedia_s0.json")["trials"]}
_users_per_trial = max(int(k[5:]) for k in _kinds if k.startswith("users") and k[5:].isdigit())   # 'users50' -> 50
CFG = dict(EPOCHS_BLOG=_train["epochs"], NEIGHBORS=_train["cfg"]["n_neighbors"], SHADOWS_BLOG=_users["shadows"],
           K_BLOG=_users["K"], R_BLOG=_rep["config"]["requests"], SEEDS_MIN=min(_seeds), SEEDS_MAX=max(_seeds),
           USERS_BLOG=_users_per_trial)
assert P["USERS_PER_TRIAL"] == CFG["USERS_BLOG"], "Section 7 compares its many-user deletions with the blog's ones"


def fill(text: str, runtime: str = "") -> str:
    """Fill in every {{Name}}, {{P.Name}} and {{CFG.Name}} of ``text`` (and {{RUNTIME}} with ``runtime``); a number
    that is missing or still pending ('??') raises an error."""
    def value(match):
        key = match.group(1)
        if key == "RUNTIME":
            return runtime
        if key.startswith("P."):
            return str(P[key[2:]])
        if key.startswith("CFG."):
            return str(CFG[key[4:]])
        number = N.get(key)
        assert number not in (None, "??"), f"{key} is missing from report/numbers*.json"
        return str(number)
    filled = re.sub(r"\{\{([\w.]+)\}\}", value, text)
    assert "{{" not in filled, filled[filled.index("{{"):][:80]
    return filled


cells, sections, SECTION = [], [], ["0"]       # all cells, the section of each code cell, and the section being built


def section(name: str):
    """Assign the code cells added from now on to section ``name`` (used for the runtime table in section 0)."""
    SECTION[0] = name


def md(s: str):
    """Append a text cell with its placeholders filled in."""
    cells.append(nbf.v4.new_markdown_cell(fill(s.strip())))


def code(s: str):
    """Append a code cell with its placeholders filled in, counted towards the current section."""
    cells.append(nbf.v4.new_code_cell(fill(s.strip())))
    sections.append(SECTION[0])


SETUP = """
# Setup: on Colab, install PyG 2.8.1 and fetch our code by cloning the public repository or unzipping an uploaded
# copy; elsewhere, use the repository in LATEGRAPH_CODE. Then import the libraries, fix the seeds, limit the threads.
import os, sys, subprocess, time, json, inspect
REPO_URL = "https://github.com/yJLiGit/CS224_Final_Project_LateGraph"
CODE_DIR = os.environ.get("LATEGRAPH_CODE", "/content/CS224_Final_Project_LateGraph")   # root folder of the repository
ARCHIVES = {"CS224_Final_Project_LateGraph.zip": "CS224_Final_Project_LateGraph",       # accepted uploads of the code:
            "lategraph_code.zip": "lategraph"}                                         # archive -> the folder it unpacks to
if "google.colab" in sys.modules:
    installed = subprocess.run("pip -q install torch_geometric==2.8.1 scikit-learn", shell=True, capture_output=True,
                               text=True)
    if installed.returncode != 0:                                       # PyTorch ships with Colab; report a failed install
        raise RuntimeError("pip install failed:\\n" + installed.stderr[-2000:])
    if not os.path.isdir(os.path.join(CODE_DIR, "lategraph")):
        uploaded = [name for name in ARCHIVES if os.path.exists(f"/content/{name}")]
        if uploaded:                                                    # unpack the uploaded archive into /content
            subprocess.run(["unzip", "-q", "-o", f"/content/{uploaded[0]}", "-d", "/content"], check=True)
            CODE_DIR = f"/content/{ARCHIVES[uploaded[0]]}"
        elif subprocess.run(["git", "clone", "-q", REPO_URL, CODE_DIR]).returncode != 0:   # or clone the repository
            raise RuntimeError(f"git clone {REPO_URL} failed: push the repository first and check REPO_URL, "
                               "or upload CS224_Final_Project_LateGraph.zip to /content and run this cell again")
    os.environ.setdefault("LATEGRAPH_HOME", "/content/lategraph_home")      # the downloaded data go here
if not os.path.isdir(os.path.join(CODE_DIR, "lategraph")):
    raise RuntimeError(f"the lategraph package is not in {CODE_DIR}: set LATEGRAPH_CODE to the repository root")
sys.path.insert(0, CODE_DIR)

import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
import torch_geometric, lategraph
from lategraph import notebook_helpers as H           # helpers shared by all sections (lategraph/notebook_helpers.py)
torch.set_num_threads({{P.THREADS}})                  # the thread count of a Colab CPU
torch.manual_seed(0)
np.random.seed(0)
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 24)
git = subprocess.run(["git", "-C", CODE_DIR, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
where = f"commit {git.stdout.strip()}" if git.returncode == 0 else "from a local folder, not a git clone"
print(f"torch {torch.__version__} | PyG {torch_geometric.__version__} | lategraph {lategraph.__version__} found ({where})")
"""
REPO_LINK = re.search(r'REPO_URL\s*=\s*"([^"]*)"', SETUP).group(1)      # REPO_URL above is the only place where the repository is named

# ================================================================================================ section 0: overview
SUMMARY = """
# You deleted the user. Your GNN didn't. Exact repair of temporal GNN memory with PyG

**Stanford CS 224W final project by Yijin Li and Lexi Zhou.** This notebook accompanies our blog post. Code, tests and all
saved results live in [our repository](REPO_LINK).

**In one paragraph.** A temporal GNN such as TGN gives every user and every item a memory vector and refreshes it whenever
they interact; it is trained to predict which item a user will interact with next (**future link prediction**). Suppose a
user then asks us to erase their data. Dropping their rows from the event log leaves the memory untouched: it has already
absorbed the events, and every later update that read an affected memory carried the trace further (we call those updates
the *dependency cone* of the deletion). Below, we measure this leak in PyTorch Geometric (PyG) and fix it with **exact
repair of the cone**, implemented in `RetroactiveTGNMemory`, a subclass of PyG's `TGNMemory`, together with bit-exact and
block-invariant variants. The weights are frozen after training everywhere, so the deleted events exist only in the memory.

**Map of the notebook** (last column: the matching section of the blog post)

| section | contents | blog |
|---|---|---|
| 1 | install PyG, fetch our `lategraph` package | |
| 2 | Wikipedia from PyG's `JODIEDataset`, with the preprocessing written out; the deployment period cut into steps | §1 |
| 3 | TGN as in PyG's `examples/tgn.py` (`TGNMemory`, `TransformerConv`): the model and one training epoch written out, a short training run | §2 |
| 4 | evaluating with a carried-over versus a rebuilt memory; the evaluation loop written out | §7 |
| 5 | exact repair with `RetroactiveTGNMemory`: the cone rule, one user's deletion, the step index | §4, §6 |
| 6 | measuring the leak: a likelihood-ratio audit with shadow streams, for interactions and for users | §3.1–3.3 |
| 7 | plain, bit-exact and block-invariant repair, compared bit for bit with "never seen" | §5 |
| 8 | several requests in a row: cost, a single batched replay, float32 drift, the audit | §3.3, §6 |
| 9 | DyGFormer, a model without memory: short training, scoring time against TGN, saved accuracy | §8 |
| 10 | late events, inserted into the past instead of deleted | §9 |
| 11 | a contractive memory cell with an error bound; exact counterfactual explanations | §7, §10 |
| 12 | the blog's figures and key numbers, redrawn from the saved results | all |
| 13 | four blog results rerun at full scale with the blog's own scripts (Wikipedia: both audits, block invariance, both memory protocols) | §3, §5, §7 |

**Runtime.** {{RUNTIME}}

**Notebook numbers versus blog numbers.** Sections 2–11 are scaled-down versions of the blog's experiments: one dataset
(Wikipedia), a TGN trained here for {{P.EPOCHS}} epochs instead of {{CFG.EPOCHS_BLOG}}, one seed instead of
{{CFG.SEEDS_MIN}}–{{CFG.SEEDS_MAX}}, and fewer shadow streams. Expect values near the blog's, not identical ones. CPU
training also varies slightly between machines and thread counts, so rerunning the notebook will not reproduce the saved
outputs exactly, and whether two memories are bit-identical (Sections 5–8) is decided by the math library of the machine
you run on. Any number written in a text cell is taken from `report/numbers.json` or `report/numbers2.json`, the same
files the blog post draws on (built by `scripts/make_numbers_final.py` and `scripts/make_numbers_final2.py`). The post
quotes the main numbers of *our full runs*, the experiments saved in `results/`; the text cells here quote some more of
them. Section 12 re-plots the blog's figures from the per-run files in `results/` using the blog's plotting code, and
Section 13 repeats four of its experiments at full scale. Begin with Section 1.
""".replace("REPO_LINK", REPO_LINK)
md(fill(SUMMARY, "Measured when the outputs are baked (`python notebooks/make_notebook_final.py --bake`)."))

# ================================================================================================ section 1: setup
section("1")
md("""
## 1. Setup
**What the next cell does.**
* On Colab, it installs PyG 2.8.1 (PyTorch is preinstalled) and gets our code, by cloning the public repository or, if you
  uploaded `CS224_Final_Project_LateGraph.zip` or `lategraph_code.zip`, by unpacking that archive. If both fail, it stops
  with an error that explains what to do.
* Elsewhere, it uses the repository at the path given by `LATEGRAPH_CODE`.
* It imports `lategraph` (retroactive memory, time-ordered neighbour store, streaming evaluation, models) and
  `lategraph.notebook_helpers`, the documented helper functions used throughout, then fixes the seeds and limits PyTorch
  to {{P.THREADS}} threads, as on a Colab CPU.
""")
code(SETUP)

# ================================================================================================ section 2: the data
section("2")
md("""
## 2. Data: an interaction stream, deployed step by step
**Dataset.** Wikipedia from PyG's `JODIEDataset` (Kumar et al., KDD 2019) has {{DsEventsWiki}} events, each one a user
editing a page, with features of the edit's text. The task is to predict future links.

**Deployment.** As in PyG, time decides the split. Training uses the first period and model selection the validation
period; then the model is **deployed** on the test period, which it consumes {{P.BQ}} events at a time
(`make_test_steps`). Because an event's step follows from its timestamp alone, deleting events never moves another event to
a different step. Deletion requests arrive in the middle of the test period and only ever concern post-training events.

**What the next cell does.** It loads the data, splits the test period into steps, and selects the **returning users**,
who were active before the test period and again after deployment; Sections 5–8 serve their requests. Each request erases
the user's post-deployment activity, and the histogram shows how large that is (in our full runs, the median request
covers {{UlEventsMedWiki}} events).
""")
code("""
# Wikipedia from PyG's JODIEDataset (through lategraph.data), and the deployed test period in steps of {{P.BQ}} events.
from lategraph.data import load_jodie
S = load_jodie("wikipedia")                        # the first call downloads the csv (into LATEGRAPH_HOME)
print(S.summary())
ts = H.make_test_steps(S, bq={{P.BQ}})                  # ts.events[j]: the events of test step j; ts.table: every event
jdel = ts.J // 2                                   # the deletion requests of Sections 5-7 arrive mid-test-period
print(f"test period: {ts.J} steps; the request arrives at step {jdel}, after {ts.end(jdel) - S.test0:,} test events")

# returning users: 3 or more events before the test period, and at least 1 since deployment (before the request)
src = S.src.numpy()
hist_cnt = np.bincount(src[:S.test0], minlength=S.num_nodes)
win_cnt = np.bincount(src[S.test0:ts.end(jdel)], minlength=S.num_nodes)
returning = (hist_cnt >= 3) & (win_cnt >= 1)
print(f"{returning.sum():,} returning users, with a median of {np.median(win_cnt[returning]):.0f} events since deployment")
log_bins = np.unique(np.round(np.logspace(0, np.log10(win_cnt.max() + 1), 30))) - 0.5   # whole counts, log-spaced
fig, ax = plt.subplots(figsize=(6, 2.5))
ax.hist(win_cnt[returning], bins=log_bins, color="#3182ce")
ax.set_xscale("log")
ax.set_xlabel("events since deployment, before the request (log scale)")
ax.set_ylabel("users")
ax.set_title("What a user-level deletion request deletes")
plt.show()
""")
md("""
**The preprocessing, written out.** `load_jodie` is a thin wrapper around PyG. The next cell does the same three things in
the open: it loads the dataset as a `TemporalData` object (one row per event, sorted by time), splits it **by time** into
70% training, 15% validation and 15% test events with PyG's own `train_val_test_split`, and reads off the range of item
ids from which negative examples are drawn. It then checks that this gives exactly the stream `S` used everywhere below.
""")
code("""
# The data preprocessing written out with PyG, and checked against the stream S loaded above.
from torch_geometric.datasets import JODIEDataset
from lategraph import paths
data = JODIEDataset(str(paths.JODIE_ROOT), name="wikipedia")[0]     # the folder used above: no second download
print(data)                                        # TemporalData: src (user), dst (item), t (seconds), msg (features)
train_data, val_data, test_data = data.train_val_test_split(val_ratio=0.15, test_ratio=0.15)   # cut at time quantiles
print(f"split by time: {train_data.num_events:,} training, {val_data.num_events:,} validation, "
      f"{test_data.num_events:,} test events; the test period starts at t = {int(test_data.t.min()):,} s")
users, items = data.src.unique(), data.dst.unique()
print(f"{users.numel():,} users (ids {int(users.min())}-{int(users.max())}) and {items.numel():,} items "
      f"(ids {int(items.min())}-{int(items.max())}); a negative example is a random item id from that range")
print(f"first event: user {int(data.src[0])} edits item {int(data.dst[0])} at t = {int(data.t[0])} s, "
      f"with {data.msg.size(-1)} features")
columns = ((data.src, S.src), (data.dst, S.dst), (data.t, S.t), (data.msg, S.msg))
same_events = all(torch.equal(a, b) for a, b in columns)
same_split = (train_data.num_events, train_data.num_events + val_data.num_events) == (S.val0, S.test0)
same_items = (int(items.min()), int(items.max())) == (S.dst_min, S.dst_max)
print(f"same events as S: {same_events} | same split: {same_split} | same item range: {same_items}")
""")

# ================================================================================================ section 3: TGN in PyG
section("3")
md(r"""
## 3. TGN in PyG
`lategraph/model.py` builds PyG's TGN exactly as `examples/tgn.py` does. Think of a recurrent network whose hidden state is
kept separately for each node: every user and item owns a memory vector that changes only when that node is involved in
an event. The model has three parts:

* **Memory:** PyG's `TGNMemory` with `IdentityMessage` and `LastAggregator`. For each node $n$ in a batch, its latest event
  $e$ there (partner $o$, features $x_e$) drives the update
  $s_n \leftarrow \mathrm{GRU}([s_n \,\|\, s_o \,\|\, x_e \,\|\, \phi(t_e - \tau_n)],\; s_n)$, where $\phi$ is a learned
  encoding of time and $\tau_n$ the moment $n$ was last updated. Nothing can undo a GRU step afterwards: to take an event
  out, the updates that followed it have to be computed again.
* **Embedding:** a `TransformerConv` attending over the node's {{CFG.NEIGHBORS}} most recent temporal neighbours, with
  $[\phi(\Delta t) \,\|\, x_e]$ as edge features.
* **Decoder:** an MLP producing the link score $s(u, v)$.

**What the next cell does.** It trains the model for {{P.EPOCHS}} epochs with PyG's loop (`lategraph.train.train_tgn`:
time-ordered batches, Adam, one random negative per positive, best validation epoch kept) and saves a copy of the memory
left over from training for Section 4. For comparison, our full runs trained for {{CFG.EPOCHS_BLOG}} epochs and reached a
validation AP of {{ValApWiki}} on Wikipedia.
""")
code("""
# PyG's TGN (lategraph.model.TGN = TGNMemory + TransformerConv embedding + MLP decoder), trained with PyG's loop.
from lategraph.model import TGN, TGNConfig
from lategraph.train import train_tgn
t0 = time.perf_counter()                           # running time (unlike a laptop's wall clock, it skips sleep)
model, info = train_tgn(S, TGNConfig(), epochs={{P.EPOCHS}}, seed=0, threads={{P.THREADS}},
                        log=H.epoch_logger())       # batches of 200, Adam 1e-4, one printed line per epoch
print(f"validation AP {info['best_val_ap']:.4f} (best epoch {info['best_epoch']} of {{P.EPOCHS}}, {time.perf_counter() - t0:.0f} s)")
carried = {name: tensor.clone() for name, tensor in model.state_dict().items()
           if name.startswith("memory.")}           # the memory that training leaves behind (Section 4)
print(model.memory)                                # PyG's TGNMemory with its GRU update
print(model.gnn.conv)                              # the TransformerConv layer from PyG
""")
md("""
**What the next cell shows.** The source of the three modules in `lategraph/model.py`:
* `GraphAttentionEmbedding`: a single PyG `TransformerConv` over each node's temporal neighbours, whose edge attributes
  combine the encoded age of the neighbour's event with that event's features;
* `LinkPredictor`: the MLP decoder;
* `TGN`: creates PyG's `TGNMemory` (with `IdentityMessage` and `LastAggregator`) and connects the three modules.

`TGNConfig` switches between the variants studied in the blog, such as other memory updaters (including the contractive
cells) and other embeddings. This notebook uses the default: a GRU memory with the attention embedding.
""")
code("""
# The GNN of this notebook in lategraph/model.py: the embedding layer, the decoder and the container that joins them.
from lategraph import model as model_py, train as train_py
for module in (model_py.GraphAttentionEmbedding, model_py.LinkPredictor, model_py.TGN):
    H.show_source(module)
""")
md("""
**The same model, written out.** So that the model is defined in this notebook and not only imported, the next cell
builds it directly from PyG's parts: `TGNMemory` (with `IdentityMessage` and `LastAggregator`) for the memory, one
`TransformerConv` for the embedding and an MLP for the link score. This is all that the default model of
`lategraph/model.py` contains. The cell then copies the trained weights into this hand-built model, feeds it and a
second instance of the package's model the same 200 events, and checks that both return the same memories, embeddings
and scores.
""")
code("""
# The model of this notebook, built from PyG's parts and checked against the trained one.
from torch.nn import Linear
from torch_geometric.nn import TGNMemory, TransformerConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator

class GraphAttentionEmbedding(torch.nn.Module):
    \"\"\"Step 3, the embedding: every node attends over its latest partners with one TransformerConv layer.\"\"\"

    def __init__(self, in_channels, out_channels, msg_dim, time_enc):
        \"\"\"Two attention heads of out_channels // 2 each; an edge carries an encoded time and the event's features.\"\"\"
        super().__init__()
        self.time_enc = time_enc                    # the memory's own time encoder, shared
        self.conv = TransformerConv(in_channels, out_channels // 2, heads=2, dropout=0.1,
                                    edge_dim=msg_dim + time_enc.out_channels)

    def forward(self, x, last_update, edge_index, t, msg):
        \"\"\"Embeddings of the nodes with memories x, from the edges edge_index (neighbour -> centre) of events at
        times t with features msg.\"\"\"
        rel_t = last_update[edge_index[0]] - t      # the neighbour's last update, relative to the interaction
        edge_attr = torch.cat([self.time_enc(rel_t.to(x.dtype)), msg], dim=-1)
        return self.conv(x, edge_index, edge_attr)  # two heads of 50 = 100 numbers per node

class LinkPredictor(torch.nn.Module):
    \"\"\"Step 4, the decoder: an MLP that turns the embeddings of a user and an item into the logit of a link.\"\"\"

    def __init__(self, dim):
        \"\"\"One linear map per side, and a final layer with a single output.\"\"\"
        super().__init__()
        self.lin_src, self.lin_dst, self.lin_final = Linear(dim, dim), Linear(dim, dim), Linear(dim, 1)

    def forward(self, z_src, z_dst):
        \"\"\"Logits [B, 1] for the links between z_src[i] and z_dst[i].\"\"\"
        return self.lin_final((self.lin_src(z_src) + self.lin_dst(z_dst)).relu())

# steps 1 and 2: PyG's memory; the message is [s_n || s_o || x_e || phi(dt)], and a GRU writes it into the memory
own_memory = TGNMemory(S.num_nodes, S.msg_dim, memory_dim=100, time_dim=100,
                       message_module=IdentityMessage(S.msg_dim, 100, 100), aggregator_module=LastAggregator())
own_gnn = GraphAttentionEmbedding(100, 100, S.msg_dim, own_memory.time_enc)
own_pred = LinkPredictor(100)
# compare with a second instance of lategraph's model that carries the trained weights and memories, so that the
# trained model itself stays exactly as it is
reference = TGN(S.num_nodes, S.msg_dim, TGNConfig()).eval()          # eval(): no dropout, memories are read as stored
reference.load_state_dict(model.state_dict())
for part in (own_memory, own_gnn, own_pred):
    part.eval()
own_memory.load_state_dict(reference.memory.state_dict())           # the trained weights, and the memory vectors
own_gnn.load_state_dict(reference.gnn.state_dict())
own_pred.load_state_dict(reference.link_pred.state_dict())

batch = slice(S.test0, S.test0 + 200)                                # the first 200 test events
draw = torch.Generator().manual_seed(0)                              # its own generator: later cells are unaffected
edge_index = torch.randint(0, 30, (2, 80), generator=draw)           # 80 edges between 30 of the batch's nodes
with torch.no_grad():
    for memory in (reference.memory, own_memory):                    # steps 1 and 2 on the same events
        memory.update_state(S.src[batch], S.dst[batch], S.t[batch], S.msg[batch])
    n_id = torch.cat([S.src[batch], S.dst[batch]]).unique()[:30]
    mem_a, lu_a = reference.memory(n_id)
    mem_b, lu_b = own_memory(n_id)
    z_a = reference.gnn(mem_a, lu_a, edge_index, S.t[batch][:80], S.msg[batch][:80])       # step 3 on the same inputs
    z_b = own_gnn(mem_b, lu_b, edge_index, S.t[batch][:80], S.msg[batch][:80])
    s_a, s_b = reference.link_pred(z_a[:15], z_a[15:]), own_pred(z_b[:15], z_b[15:])      # step 4
weights = {id(p): p.numel() for part in (own_memory, own_gnn, own_pred) for p in part.parameters()}
print(f"hand-built model: {sum(weights.values()):,} weights in {len(weights)} tensors")
print(f"after the same 200 events: same memories {torch.equal(mem_a, mem_b)} | same embeddings "
      f"{torch.equal(z_a, z_b)} | same link scores {torch.equal(s_a, s_b)}")
""")
md("""
**One training epoch, line by line.** The next cell re-implements one epoch of `train_tgn` (`lategraph/train.py`) on a new
model, calling PyG's modules directly. For each batch of {{P.BQ}} training events, in time order, it
1. draws one random negative item per event;
2. collects the batch's nodes and their last {{CFG.NEIGHBORS}} temporal neighbours with `LastNeighborLoader`;
3. reads their memories from `TGNMemory` and embeds them with the `TransformerConv` layer;
4. scores the true and the negative links and takes an optimizer step on the binary cross-entropy;
5. only afterwards writes the batch into the memory and the neighbour lists, so that no batch is predicted with knowledge
   of itself.

The printed loss is close to that of `train_tgn`'s first epoch above, yet not identical: with {{P.THREADS}} CPU threads,
training is not bit-reproducible from run to run (with a single thread it is).
""")
code("""
# One epoch of PyG's TGN training loop, written out (train_tgn above runs it every epoch and keeps the best epoch).
from torch_geometric.nn.models.tgn import LastNeighborLoader
from lategraph.train import fixed_batches

def train_one_epoch(tgn, seed=0):
    \"\"\"Train tgn for one pass over the training events, as PyG's examples/tgn.py does. Returns the mean loss per
    event.\"\"\"
    memory, gnn, link_pred = tgn.memory, tgn.gnn, tgn.link_pred        # TGNMemory, TransformerConv embedding, decoder
    neighbors = LastNeighborLoader(S.num_nodes, size={{CFG.NEIGHBORS}})        # every node's latest interactions
    optimizer = torch.optim.Adam(tgn.parameters(), lr=1e-4)
    bce = torch.nn.BCEWithLogitsLoss()
    row = torch.empty(S.num_nodes, dtype=torch.long)                   # node id -> its row in the batch's subgraph
    negatives = torch.Generator().manual_seed(seed)                    # the same negative draws as train_tgn
    tgn.train()
    memory.reset_state()
    neighbors.reset_state()
    loss_sum, n_events = 0.0, 0
    for lo, hi in fixed_batches(0, S.val0, {{P.BQ}}):
        src_b, dst_b, t_b, msg_b = S.src[lo:hi], S.dst[lo:hi], S.t[lo:hi], S.msg[lo:hi]
        neg = torch.randint(S.dst_min, S.dst_max + 1, (hi - lo,), generator=negatives)   # one random item per event
        optimizer.zero_grad()
        n_id, edge_index, e_id = neighbors(torch.cat([src_b, dst_b, neg]).unique())   # the nodes and their neighbours
        row[n_id] = torch.arange(n_id.size(0))
        z, last_update = memory(n_id)                                  # the memories from before the batch
        z = gnn(z, last_update, edge_index, S.t[e_id], S.msg[e_id])    # attend over the timestamped edges
        pos = link_pred(z[row[src_b]], z[row[dst_b]])
        negs = link_pred(z[row[src_b]], z[row[neg]])
        loss = bce(pos, torch.ones_like(pos)) + bce(negs, torch.zeros_like(negs))
        memory.update_state(src_b, dst_b, t_b, msg_b)                  # the batch enters the memory only now ...
        neighbors.insert(src_b, dst_b)                                 # ... and the neighbour lists too
        loss.backward()
        optimizer.step()
        memory.detach()
        loss_sum += loss.item() * (hi - lo)
        n_events += hi - lo
    return loss_sum / n_events

torch.manual_seed(0)
t0 = time.perf_counter()
fresh_loss = train_one_epoch(TGN(S.num_nodes, S.msg_dim, TGNConfig()))   # a fresh TGN, initialised like train_tgn's
print(f"one epoch written out: mean loss {fresh_loss:.4f} ({time.perf_counter() - t0:.0f} s); "
      f"train_tgn's first epoch: {info['history'][0]['loss']:.4f}")
"""),

# ================================================================================================ section 4: the two protocols
section("4")
md("""
## 4. Two ways to evaluate the memory: carried over from training, or rebuilt
**Two protocols.** PyG's TGN example evaluates the test events with the memory that remains after the training pass. We
call it the *carried-over* memory; it was accumulated while the weights were still being updated. The other option is to
**rebuild** the memory: start from zero and replay the history (training plus validation events) with the final, frozen
weights, which is what a deployed model would do after a restart.

**Why the audits start from the rebuilt memory.** It is fully determined by the final weights and the event log. Whoever
has the weights can therefore recompute it, verify it bit for bit and simulate it inside shadow streams. For that reason
every deletion experiment in this notebook and in the blog starts from it (`warmup` in Section 5), as a from-scratch replay
must. The carried-over memory reflects every intermediate weight of the training run and cannot be reconstructed from the
deployed model plus the log. (Repair itself would work the same way on a carried-over memory, starting from its state at
deployment.)

**What the next cell does, and what to expect.** It computes the test AP of the TGN trained above under both protocols,
with the code behind the blog's Figure 12 (`scripts/eval_test_ap.py`, loaded via `load_script`). They disagree. Across
our full runs, rebuilding lowers TGN's test AP by {{PtGapGruWiki}} points on Wikipedia and {{PtGapGruLastfm}} on LastFM, and
rebuilding in the order of PyG's training mode does not help ({{PtTrainOrderGruMooc}} on MOOC versus {{PtCarriedGruMooc}}
carried over), so the difference stems from the moving weights, not from the processing order. A model trained for only a
few epochs, like this one, can show a larger and more variable gap, because its weights were still changing quickly.
Section 13 repeats the measurement for a TGN trained as in the blog.
""")
code("""
# Test AP under both protocols (one random negative per test event, fixed seed), with scripts/eval_test_ap.py's functions.
eval_test_ap = H.load_script("eval_test_ap")
t0 = time.perf_counter()
ap_carried, _ = eval_test_ap.test_ap_carried(model, S, carried)            # PyG's example: the memory training left
ap_rebuilt, val_rebuilt = eval_test_ap.test_ap(model, S, also_val=True)    # reset, then the history with the final weights
gap_points = 100 * (ap_carried - ap_rebuilt)
print(f"test AP with the memory carried over from training: {ap_carried:.4f}")
print(f"test AP with the memory rebuilt with the final weights: {ap_rebuilt:.4f} "
      f"({gap_points:.1f} points lower; validation AP {val_rebuilt:.4f} rebuilt, "
      f"{info['best_val_ap']:.4f} during training) [{time.perf_counter() - t0:.0f} s]")
""")
md("""
**The evaluation, written out.** The next cell is PyG's test loop in full, for the first protocol (the carried-over
memory). Each batch of {{P.BQ}} test events is scored against one random item per event, *from the memories as they were
before the batch*; only then is the batch written into the memory and the neighbour lists. The average precision (AP) of a
batch asks how well the true items rank above the random ones, and the test AP is the mean over the batches. The loop runs
on a second instance of the model, so the trained model is left as it is, and its result is compared with the number
that `scripts/eval_test_ap.py` gave above.
""")
code("""
# PyG's evaluation loop written out: test AP with the memory carried over from training.
from sklearn.metrics import average_precision_score

@torch.no_grad()
def test_ap_written_out(tgn, memory_state, seed):
    \"\"\"Test AP of tgn, starting from the memory in memory_state: the mean over the test batches of the average
    precision of the true items against one random item per event (drawn with seed).\"\"\"
    memory, gnn, link_pred = tgn.memory, tgn.gnn, tgn.link_pred
    memory.memory.copy_(memory_state["memory.memory"])               # the memory exactly as training left it
    memory.last_update.copy_(memory_state["memory.last_update"])
    neighbors = LastNeighborLoader(S.num_nodes, size={{CFG.NEIGHBORS}})
    for lo, hi in fixed_batches(0, S.test0, {{P.BQ}}):                    # neighbour lists of all earlier events
        neighbors.insert(S.src[lo:hi], S.dst[lo:hi])
    row = torch.empty(S.num_nodes, dtype=torch.long)                 # node id -> its row in the batch's subgraph
    negatives = torch.Generator().manual_seed(seed)
    aps = []
    for lo, hi in fixed_batches(S.test0, S.num_events, {{P.BQ}}):
        src_b, dst_b, t_b, msg_b = S.src[lo:hi], S.dst[lo:hi], S.t[lo:hi], S.msg[lo:hi]
        neg = torch.randint(S.dst_min, S.dst_max + 1, (hi - lo,), generator=negatives)    # one random item per event
        n_id, edge_index, e_id = neighbors(torch.cat([src_b, dst_b, neg]).unique())
        row[n_id] = torch.arange(n_id.size(0))
        z, last_update = memory(n_id)                                # the memories from before the batch: no peeking
        z = gnn(z, last_update, edge_index, S.t[e_id], S.msg[e_id])
        pos = link_pred(z[row[src_b]], z[row[dst_b]]).squeeze(-1)    # scores of the true items ...
        negs = link_pred(z[row[src_b]], z[row[neg]]).squeeze(-1)     # ... and of the random ones
        labels = np.r_[np.ones(hi - lo), np.zeros(hi - lo)]
        aps.append(average_precision_score(labels, torch.cat([pos, negs]).sigmoid().numpy()))
        memory.update_state(src_b, dst_b, t_b, msg_b)                # only now does the batch enter the memory ...
        neighbors.insert(src_b, dst_b)                               # ... and the neighbour lists
    return float(np.mean(aps))

evaluated = TGN(S.num_nodes, S.msg_dim, TGNConfig()).eval()          # a second instance with the trained weights
evaluated.load_state_dict(model.state_dict())
own_ap = test_ap_written_out(evaluated, carried, seed=eval_test_ap.TEST_NEG_SEED)    # the same negatives as above
print(f"test AP, loop written out: {own_ap:.4f} | scripts/eval_test_ap.py: {ap_carried:.4f} | "
      f"difference: {abs(own_ap - ap_carried):.1e}")
""")

# ================================================================================================ section 5: exact repair
section("5")
md("""
## 5. Exact repair: delete a user, recompute only the cone
**The class.** `RetroactiveTGNMemory` (`lategraph/memory.py`) inherits from PyG's `TGNMemory` and keeps its weights and its
update rule. What it adds is a **journal** that records, step by step, each node update together with its event, its
partner, and the node's memory before and after.

**What the next cell does.** It prepares the deployed memory that all deletions below start from: `warm` is the history
replayed with the final weights (Section 4's rebuilt memory), and `base` continues from `warm` through the test steps that
precede the request, journaling each one.
""")
code("""
# The deployed memory: a RetroactiveTGNMemory with the trained weights that replays the history (Section 4's rebuilt
# memory), then the test steps before the request, logging node, event, partner and memories in the journal.
warm = H.new_memory(model, ts)                     # short for RetroactiveTGNMemory.from_trained(model.memory, ts.table)
warm.warmup(0, S.test0)                            # training and validation events, in batches, with the final weights
base = H.run_steps(H.new_memory(model, ts).copy_state_from(warm), ts, 0, jdel)     # steps 0 to jdel-1, all in the journal
win = ts.window(jdel)                              # test events seen by the deployed model before the request
journaled = sum(record.nodes.numel() for record in base.journal.values())
print(f"deployed memory at step {base.step}: {journaled:,} journaled node "
      f"updates for {win.numel():,} events ({base.journal_bytes() / 2**20:.0f} MB of journal)")
""")
md("""
**The repair rule.** Two calls serve a deletion request: `edit(delete=...)` rewrites the past, then `repair("exact")` moves
forward from the earliest deleted event. For every update on its way it asks two questions: did the update's event or
partner change, and does it read a memory that has changed (a "dirty" memory)? If either answer is yes, the update is
recomputed; otherwise its result is copied from the journal. The recomputed updates form the dependency cone.

**What the next cell shows.** The lines of `lategraph/memory.py` that apply the rule to one step. In that code, `same`
flags updates whose event and partner match the journal, `reads_dirty` flags updates that read a changed memory, and `aff`
flags the cone, the updates that get recomputed.
""")
code("""
# Where RetroactiveTGNMemory's repair decides what belongs to the dependency cone (lategraph/memory.py).
from lategraph.memory import RetroactiveTGNMemory
H.show_source(RetroactiveTGNMemory._repair_indexed, first="same = in_old", last="aff = ~same | reads_dirty")
""")
md("""
**A real request.** Repair also fixes the journal, so a later request builds on the corrected history (Section 8 relies on
this). The next cell erases everything one returning user did since deployment. The user is drawn at random among those
active in several steps, so that the cone is worth looking at. Three memories are then compared:
* exact repair;
* **replay**: go back to the first deleted event and recompute every later update;
* a model that **never saw** the user's events: the same steps, run without them.

In float32, exact repair can disagree with the other two in the lowest bits, since the rounding of a row in a matrix
product may depend on the number of rows in the call. Section 7 explains when this happens and how to avoid it.
""")
code("""
# A single request: delete all that a returning user did since deployment; compare exact repair and replay with "never seen".
user_step = src[win.numpy()] * ts.J + ts.step[win].numpy()          # one code per (user, step) with an event
n_steps = np.bincount(np.unique(user_step) // ts.J, minlength=S.num_nodes)   # per user: steps with at least one event
eligible = np.flatnonzero(returning & (win_cnt >= 5) & (n_steps >= 3))      # active in several steps: a cone to look at
user = int(np.random.default_rng(0).choice(eligible))
# D: every event of this user since deployment
D = win[S.src[win] == user]
mem = H.new_memory(model, ts).copy_state_from(base)   # copy of the deployed memory
mem.edit(delete=D)                                    # 1) take D out of the past
stats = mem.repair("exact")                           # 2) recompute only the cone
ref = H.new_memory(model, ts).copy_state_from(base)
ref.edit(delete=D)
ref_stats = ref.repair("replay")                      # replay every update after D
# a model that never saw D: the same test steps, without D
hidden = torch.zeros(S.num_events, dtype=torch.bool)
hidden[D] = True
never = H.new_memory(model, ts).copy_state_from(warm)
never = H.run_steps(never, ts, 0, jdel, hidden)

def timed(mode):
    \"\"\"Milliseconds that the same request takes with repair(mode), on a fresh copy of the deployed memory.\"\"\"
    copy = H.new_memory(model, ts).copy_state_from(base)
    t0 = time.perf_counter()
    copy.edit(delete=D)
    copy.repair(mode)
    return 1e3 * (time.perf_counter() - t0)

ms_exact, ms_replay = (np.median([timed(mode) for _ in range(5)]) for mode in ("exact", "replay"))   # medians of 5 runs
k0 = int(ts.step[D].min())
print(f"user {user}: {D.numel()} events since deployment, the first in step {k0}; the request arrives at step {jdel}")
print(f"exact repair: recomputed {stats.recomputed:,} of the {stats.window_updates:,} node updates since then, visited "
      f"{stats.extra['visited_steps']} of {jdel - k0} steps, {ms_exact:.1f} ms; replay: {ref_stats.recomputed:,} updates, "
      f"{ms_replay:.1f} ms (median times of 5 runs)")
for label, repaired in (("exact repair", mem), ("replay", ref)):
    print(f"{label:12s} vs never seen: bit-identical {H.same_memory(repaired, never)}, largest difference "
          f"{(repaired.memory - never.memory).abs().max():.1e}")
""")
md("""
**Exact repair, written out.** The package's `repair("exact")` (`lategraph/memory.py`) also maintains a step index, backups
and the journal. The next cell keeps only the core:
1. restore every memory to its state before the earliest deleted step, using the journal;
2. visit the following steps in order; in each step, recompute (from the memory before the step) every update whose event
   or partner changed or that reads a memory that differs now, and copy all other updates from the journal.

It reproduces the memory of `repair("exact")` above exactly, bit for bit.
""")
code("""
# RetroactiveTGNMemory's exact repair (lategraph/memory.py), written out: roll back, walk forward, recompute the cone.
@torch.no_grad()
def exact_repair_written_out(m):
    \"\"\"Exact repair of the memory m after its pending edits, in two passes: undo the steps since the earliest edit,
    then redo them, recomputing an update only if its event changed or it reads a changed memory, and copying the rest
    from the journal. Returns the number of recomputed updates.\"\"\"
    k0, K = min(m.pending), m.step                       # the earliest edited step and the step the stream is at
    for k in reversed(range(k0, K)):                     # 1) undo the steps from k0 on
        record = m.journal[k]
        m.memory[record.nodes], m.last_update[record.nodes] = record.pre_mem, record.pre_lu
    changed = torch.zeros(m.num_nodes, dtype=torch.bool) # memories that now differ from the journal's trajectory
    n_recomputed = 0
    for k in range(k0, K):                               # 2) redo the later steps one by one
        old = m.journal[k]
        events = m.batch_events.get(k, torch.empty(0, dtype=torch.long))   # the step's events after the edit
        if events.numel() == 0:
            changed[old.nodes] = True                    # nothing is left in this step
            continue
        nodes, other, eid = m.choose(events)             # every node's latest event of the step, and its partner
        row = torch.searchsorted(old.nodes, nodes).clamp(max=max(old.nodes.numel() - 1, 0))
        was_updated = old.nodes[row] == nodes if old.nodes.numel() else torch.zeros_like(nodes, dtype=torch.bool)
        same = was_updated & (old.eid[row] == eid) & (old.other[row] == other)   # identical to the journaled update?
        in_cone = ~same | changed[nodes] | changed[other]   # a different update, or one that reads a changed memory
        new_mem = torch.empty(nodes.numel(), m.memory.size(1), dtype=m.memory.dtype)
        new_lu = torch.empty_like(m.last_update[nodes])
        new_mem[~in_cone], new_lu[~in_cone] = old.post_mem[row[~in_cone]], old.post_lu[row[~in_cone]]   # copied ...
        if in_cone.any():                                # ... or recomputed from the memory before the step
            new_mem[in_cone], new_lu[in_cone] = m.compute_update(nodes[in_cone], other[in_cone], eid[in_cone])
            n_recomputed += int(in_cone.sum())
        no_longer = old.nodes[~torch.isin(old.nodes, nodes)]   # nodes the deleted events no longer update here
        m.memory[nodes], m.last_update[nodes] = new_mem, new_lu
        changed[nodes] = in_cone
        changed[no_longer] = True
    m.pending = {}                                       # (the package also corrects the journal for the next request)
    return n_recomputed

again = H.new_memory(model, ts).copy_state_from(base)
again.edit(delete=D)
n_rec = exact_repair_written_out(again)
identical = torch.equal(again.memory, mem.memory) and torch.equal(again.last_update, mem.last_update)
print(f"written out: {n_rec:,} node updates recomputed (repair('exact'): {stats.recomputed:,}); the same memory as "
      f"repair('exact'), bit for bit: {identical}")
""")
md("""
**Where is the cone?** The next cell compares the journal after the repair with the journal before it, one step at a time.
The grey bars count every node update in each step since the user's first event; the orange bars count those the deletion
changed or removed. (Because removed updates are included, the orange total is near the number of recomputed updates
reported above but not equal to it.) The cone is a small slice of the stream, which is why exact repair is cheap in this
example.
""")
code("""
# The dependency cone, step by step: every node update of a step (grey) and those the deletion changed (orange).
total, changed = H.cone_per_step(mem, base, k0, jdel)
steps = np.arange(k0, jdel)
fig, ax = plt.subplots(figsize=(7.5, 2.6))
ax.bar(steps, total, color="#cbd5e0", label="node updates in the step")
ax.bar(steps, changed, color="#dd6b20", label="changed by the deletion (the cone)")
ax.set_yscale("log")                                     # log scale: a step has ~150 updates, the cone only a few
ax.set_ylim(0.8, 2 * total.max())
ax.set_xlabel("test step")
ax.set_ylabel("node updates (log scale)")
ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.set_title(f"The cone of one user's deletion: {changed.sum():,} of {total.sum():,} updates", pad=24)
plt.show()
""")
md("""
**The step index.** A naive repair walks through every later step, even steps in which no update reads a changed memory.
Ours records, for each node, the steps where it is updated and visits only steps that contain an edit or a node whose
memory changed. Each update reads only memories of nodes updated in its own step, and the journal holds those, so no
global rollback is necessary. Both variants produce bit-identical memories (`tests/test_index.py`).

**What the next cell does, and what to expect.** It times both variants and replay on {{P.STEP_TRIALS}} random deletions of
one event each. Many of these deletions change nothing (with last-message aggregation, an event that is not its nodes'
latest one in its step has no effect) and are almost free to repair, which pushes the median speed-up above the one for
edits that do recompute something. For the latter, the blog's Figure 10 (§6) times single edits by age: repair wins every
timed edit on Wikipedia (median {{BaAllSpeedWiki}}×) and edits up to 50 steps old on the other datasets
({{BaFiftySpeedReddit}}× on Reddit), while older edits are faster to replay.
""")
code("""
# Single-event deletions timed three ways: exact repair with the step index, exact repair walking every step, replay.
rng = np.random.default_rng(1)
times = {"exact, step index": [], "exact, every step": [], "replay": []}
w = H.new_memory(model, ts)
for trial in range({{P.STEP_TRIALS}}):
    d = win[rng.integers(win.numel())].view(1)              # a random event from before the request
    for name in times:
        w.copy_state_from(base)                             # back to the deployed memory
        w.use_index = name == "exact, step index"           # toggle the step index for exact repair
        w.edit(delete=d)
        t0 = time.perf_counter()
        w.repair("replay" if name == "replay" else "exact")
        times[name].append(1e3 * (time.perf_counter() - t0))
med = {name: np.median(ms) for name, ms in times.items()}
print({name: f"{ms:.1f} ms" for name, ms in med.items()})
print(f"with the step index, exact repair is {med['replay'] / med['exact, step index']:.0f}x faster than replay "
      "(median over random single deletions, including those that change nothing)")
fig, ax = plt.subplots(figsize=(5, 2.2))
ax.barh(list(med)[::-1], list(med.values())[::-1], color=["#a0aec0", "#ed8936", "#2f855a"])
ax.set_xlabel("median time per deletion (ms)")
ax.set_title("Repairing one deleted event")
plt.show()
""")

# ================================================================================================ section 6: the deletion leak
section("6")
md(r"""
## 6. The deletion leak: the memory remembers what the log forgot
**The audit** (`DeletionAudit`, a scaled-down version of `scripts/run_lira.py` and `scripts/run_lira_users.py`):
* **Candidates.** They are split at random into group A, which is observed and then deleted at the request step, and
  group B, which is never observed. A successful deletion makes the two groups indistinguishable.
* **Attacker.** It knows the weights and all other events; the only thing it lacks is which candidates were observed.
  This is intentionally strong: an audit of what the memory keeps.
* **Shadow streams.** The attacker simulates streams that each observe a random half of the candidates and then delete them
  with the method being tested.
* **Test.** For each candidate's statistic $s$, LiRA (Carlini et al. 2022) compares two Gaussians, one fitted to the
  shadow worlds that observed the candidate (mean $\mu_{in}$) and one to those that did not (mean $\mu_{out}$), with a
  pooled variance per side:
  $\Lambda = \log \mathcal{N}(s; \mu_{in}, \sigma^2_{in}) - \log \mathcal{N}(s; \mu_{out}, \sigma^2_{out})$
  (`lira_statistic`).
* **Score.** The AUC with which $\Lambda$ separates A from B. It is 0.5 if the deletion leaves no trace, and *exactly* 0.5
  after a bit-exact deletion, because then every shadow world ends with the same memory and all statistics tie.
* **Statistics.** The link score (what a user of the model can query) and the cosine similarity of the two memories (what
  someone with access to the internals can read). The "raw score" is the naive check: the score on its own.

**Deletion methods** (`delete_with`; each one removes the events from the log and the neighbour store): log-only
(`store`), `reset` (also sets the memories of the deleted events' endpoints to zero), `exact` repair, and `bexact`
(bit-exact repair, see Section 7). The neighbour store is our `TimeOrderedNeighborStore` (`lategraph/neighbors.py`,
created by `history_store`). It is used like PyG's `LastNeighborLoader`, keeps each node's {{CFG.NEIGHBORS}} latest
neighbours by event time no matter in which order events are inserted, and can delete:

```python
store = TimeOrderedNeighborStore(src, dst, t, num_nodes, size=10)   # empty store over the stream's events
store.insert(events)                     # insertion order does not matter, only which events are held
store.remove(deleted)                    # endpoints of removed events are refilled from older events
n_id, edge_index, e_id = store(nodes)    # like LastNeighborLoader(nodes); edge_index = [neighbour, centre]
```

**Deleting interactions.** The next cell audits the deletion of user–item pairs that meet for the first time during the
test period (every such pair before the request), with {{P.SHADOWS_PAIRS}} shadow streams for each method. For reference,
our full runs (more shadow streams, five datasets) find that after log-only deletion LiRA on the scores reaches
{{LiraQStoreWiki}} on Wikipedia, while the raw score alone gives just {{RawStoreWiki}}; a reset yields {{LiraQResetWiki}};
only exact repair stays at chance on every dataset.
""")
code("""
# Auditing the deletion of interactions: pairs new in the test period, half observed then deleted (A), half never
# observed (B); the deployed world and {{P.SHADOWS_PAIRS}} shadow worlds for each deletion method.
store0 = H.history_store(model, S)                 # neighbour lists after the history (shared by all worlds)
METHODS = ["store", "reset", "exact", "bexact"]    # log-only, endpoint reset, exact repair, bit-exact repair
pairs = H.pair_candidates(S, ts, jdel, seed=0)
n_events = sum(e.numel() for e in pairs.events)
print(f"{len(pairs) // 2} pairs observed and deleted (A), {len(pairs) - len(pairs) // 2} never observed (B), "
      f"{n_events:,} events")
t0 = time.perf_counter()
leak_pairs = H.DeletionAudit(model, S, ts, pairs, [jdel], METHODS, warm, store0).run(shadows={{P.SHADOWS_PAIRS}}, seed=0)
print(f"[{time.perf_counter() - t0:.0f} s]")
leak_pairs.round(3)
""")
md("""
**The audit, written out for one method.** All worlds in `DeletionAudit` are built the same way; the next cell spells this
out for log-only deletion:
1. a world runs the stream up to the request, leaving out the events of every candidate it does not observe;
2. it deletes the candidates it observed, from the log and the neighbour store (log-only deletion keeps the memory as
   is);
3. it records the mean link score of every candidate.

The deployed world observes group A; every shadow world observes a random half of the candidates, drawn exactly as
`DeletionAudit.run` draws them. `lira_statistic`, the likelihood-ratio test of the blog, then compares each candidate's
deployed score with its shadow worlds. The resulting AUC agrees with the table above to the last digit.
""")
code("""
# DeletionAudit's audit written out for log-only deletion: the deployed world, the shadow worlds, the likelihood ratio.
from sklearn.metrics import roc_auc_score
stats_of = H.DeletionAudit(model, S, ts, pairs, [jdel], ["store"], warm, store0).statistics   # each candidate's mean score
now = int(ts.grid.T[jdel])                                    # when the candidates are scored

def one_world(observed):
    \"\"\"One shadow stream: the world in which the model saw exactly the candidates i with observed[i] = True and then
    deleted them from the log only. Returns every candidate's mean link score in that world.\"\"\"
    hidden = pairs.later.clone()                              # events after the request belong to no world
    for i in np.flatnonzero(~observed):
        hidden[pairs.events[i]] = True                        # a candidate this world never observes: left out
    world = H.run_steps(H.new_memory(model, ts).copy_state_from(warm), ts, 0, jdel, hidden)   # until the request
    store = store0.clone()                                    # start from the store at deployment ...
    seen = torch.arange(ts.end(0), ts.end(jdel))
    store.insert(seen[~hidden[seen]])                         # ... and add what this world saw
    D_world = torch.sort(torch.cat([pairs.events[i] for i in np.flatnonzero(observed)])).values
    store.remove(D_world)                                     # the request: the observed candidates leave the log
    H.delete_with("store", world, D_world)                    # ... and the memory (log-only: it keeps them)
    return stats_of(world, store, now)[0]                     # every candidate's mean link score

target = one_world(pairs.y == 1)                              # deployed world: group A seen, then deleted
IN = np.random.default_rng(1000).random(({{P.SHADOWS_PAIRS}}, len(pairs))) < 0.5   # each shadow world: a random half
scores = np.stack([one_world(IN[r]) for r in range({{P.SHADOWS_PAIRS}})])
lam, ok = H.lira_statistic(scores, IN, target)
print(f"log-only deletion, written out: AUC {roc_auc_score(pairs.y[ok], lam[ok]):.3f}; "
      f"DeletionAudit above: {leak_pairs.loc['store', 'LiRA on scores (AUC)']:.3f}")
""")
md("""
**The package version.** `DeletionAudit` runs that loop for all methods and for several requests at a time. Its driver
`DeletionAudit.run` is only a few lines long: it creates the deployed and shadow worlds with `DeletionAudit.world` (the
loop above, once per method) and runs the likelihood-ratio test on the scores and on the memories. The next cell prints
both functions.
""")
code("""
# DeletionAudit.run and DeletionAudit.world in lategraph/notebook_helpers.py: the deployed world, the shadow worlds
# (the loop above, for every method) and the test.
for method in (H.DeletionAudit.run, H.DeletionAudit.world):
    H.show_source(method)
""")
md("""
**Deleting users.** Real requests usually concern *everything a user did since the model went live*: every test-period
event of theirs before the request. The next cell audits {{P.K_USERS}} deleted returning users against {{P.K_USERS}} users
whose post-deployment activity never took place, using {{P.SHADOWS_USERS}} shadow streams (the blog: {{CFG.K_BLOG}} users
per group and {{CFG.SHADOWS_BLOG}} shadow streams on Wikipedia). A user's statistic is averaged over the user's user–item
pairs. Users are easier to detect than single interactions. For reference, our full runs give AUC {{UlQStoreWiki}} on
Wikipedia after log-only deletion ({{UlQStoreLastfm}} to {{UlQStoreMooc}} over four datasets), {{UlQResetWiki}} after a
reset (an all-zero memory stands out), {{UlQExactWiki}} after exact repair, and exactly {{UlBexactMaxWiki}} after bit-exact
repair.

**How to read the raw score** (here and in the interaction table). It compares deleted candidates with never-observed
ones, which are different users or pairs, and uses no shadow world. Even a perfect deletion therefore gives the AUC of two
random halves of the candidates, which is off 0.5 by chance, and by the same amount in every run because the halves are
fixed. LiRA, in contrast, compares each candidate only with its own shadow worlds, which a bit-exact deletion makes
identical, so its AUC is exactly 0.5.
""")
code("""
# User-level audit: a deleted user loses every test event before the request. {{P.K_USERS}} deleted users (A) face
# {{P.K_USERS}} users whose post-deployment activity never happened (B); a user's statistic averages its
# user-item pairs' scores.
users = H.user_candidates(S, ts, [jdel], K={{P.K_USERS}}, seed=0)
median_events = np.median([e.numel() for e in users.events])
print(f"{len(users) // 2} + {len(users) // 2} users with a median of {median_events:.0f} "
      f"events each, {len(users.pair_u):,} user-item pairs")
t0 = time.perf_counter()
leak_users = H.DeletionAudit(model, S, ts, users, [jdel], METHODS, warm, store0).run(shadows={{P.SHADOWS_USERS}}, seed=0)
print(f"[{time.perf_counter() - t0:.0f} s]")
leak_users.round(3)
""")

# ================================================================================================ section 7: block-invariant updates
section("7")
md("""
## 7. Plain, bit-exact and block-invariant repair
**The issue.** Plain exact repair recomputes the handful of cone rows in a step and copies all other rows from the
journal, while a model that never saw the events computes every row of the step. Because BLAS can round a row differently
depending on how many rows a matrix product contains, the two float32 memories may differ in their last bits, and a strong
attacker can rank that difference (blog §5; the blog's exactness tests measured up to {{ExMaxAll}} between plain repair
and "never seen").

**Two remedies.**
* **Bit-exact repair** (`repair("exact", batch_exact=True)`) recomputes every step it visits completely, with the same
  shapes as normal processing. That is cheap for a single recent event, but large or old requests cost as much as a
  replay.
* **Block-invariant updates** attack the cause. `BlockInvariantTGNMemory` (`lategraph/blockinv.py`) runs *every* memory
  update, during normal processing and during repair, in kernel calls whose row count is a multiple of a fixed block size;
  a group of updates is padded with copies of its first row, and the padded results are discarded. Across all the tests
  behind the blog, a row's result then stopped depending on the other rows in its call and on their number, with the
  laptop's default BLAS and with Intel's MKL on x86-64 alike (on the same {{MkTrialsAll}} deletions, plain repair was
  bit-identical in {{MkNormalExactPctAll}}% and block-invariant repair in {{MkBlockExactPctAll}}%; `results/blockinv_mkl`).

This is an empirical property of the kernel library rather than a theorem, which is why the cells below test it again on
the machine running the notebook. Deterministic LLM inference relies on the same idea, either by padding to fixed shapes
(Zhao et al., 2026) or with batch-invariant kernels (He and Thinking Machines Lab, 2025). The next cell prints the full
implementation.
""")
code("""
# All of block-invariant updates (lategraph/blockinv.py): every call padded to a multiple of `block` rows.
from lategraph.blockinv import BlockInvariantTGNMemory
print(inspect.getsource(BlockInvariantTGNMemory.compute_update))
""")
md("""
**Same function, different rounding.** The block-invariant memory computes exactly the function of PyG's memory; only the
floating-point rounding can differ. The next cell builds the deployed memory twice, normally and padded to multiples of
{{P.BLOCK}} rows, and reports
* how far apart the two memories and their link scores are, and
* what padding costs during normal processing: the median time per step over {{P.STEP_REPS}} passes per mode, alternating
  the modes after one untimed pass each so that neither benefits from caches warmed by the other.

For reference, our full runs found link scores within {{BiScoreDiffWiki}} on Wikipedia and a time per step of
{{BiStepRatioMin}}–{{BiStepRatioMax}}× depending on the dataset, measured on a busy laptop CPU.
""")
code("""
# The deployed memory in both modes: normal (one kernel call per step, as in PyG) and block-invariant (every call
# padded to a multiple of {{P.BLOCK}} rows).
from lategraph.stream import score_pairs
MODES = {"normal": 0, "block": {{P.BLOCK}}}           # block size per mode (0 = plain RetroactiveTGNMemory)
warm_m = {"normal": warm, "block": H.new_memory(model, ts, block={{P.BLOCK}})}
warm_m["block"].warmup(0, S.test0)                 # replay the history with padded calls
base_m = {mode: H.run_steps(H.new_memory(model, ts, block).copy_state_from(warm_m[mode]), ts, 0, jdel)
          for mode, block in MODES.items()}          # both up to the request
# time per step of normal processing: one untimed pass per mode, then {{P.STEP_REPS}} timed passes in turn (median)
ms_step = H.time_normal_processing(model, ts, {mode: (warm_m[mode], block) for mode, block in MODES.items()}, jdel,
                                   reps={{P.STEP_REPS}})
store_req = store0.clone()                         # neighbour lists when the request arrives
store_req.insert(win)
q = win[torch.randperm(win.numel(), generator=torch.Generator().manual_seed(0))[:2000]]   # 2,000 random test events as queries
now = int(ts.grid.T[jdel])
sc = {mode: score_pairs(model, base_m[mode], store_req, ts.table, S.src[q], S.dst[q], now) for mode in base_m}
print(f"the same function: memories differ by at most {(base_m['normal'].memory - base_m['block'].memory).abs().max():.1e}, "
      f"link scores by at most {(sc['normal'] - sc['block']).abs().max():.1e}")
print(f"normal processing (median of {{P.STEP_REPS}} passes after a warm-up): {ms_step['normal']:.2f} ms per step; padded to "
      f"multiples of {{P.BLOCK}} rows: {ms_step['block']:.2f} ms per step")
""")
md("""
**The comparison helper.** The following cells rely on `compare_repairs` (`lategraph/notebook_helpers.py`, printed by the
next cell): every repair starts from its own copy of the same journaled memory, and the never-seen model runs the same
steps with the deleted events removed.
""")
code("""
# compare_repairs in lategraph/notebook_helpers.py.
H.show_source(H.compare_repairs)
""")
md("""
**What the next cell does.** It serves {{P.BLOCK_TRIALS}} requests of each of two kinds: erase everything one random
returning user did since deployment, and erase everything {{P.USERS_PER_TRIAL}} random returning users did, in one go.
`compare_repairs` checks every repair bit for bit against a model that never saw those events: plain repair, bit-exact
repair and replay in normal mode, plain repair and replay in block mode. The table counts, per kind of request, how many
deletions each repair reproduces bit for bit, and lists median times, so you can see the cost for small and large
requests.

**What our full runs found.** Plain repair matched "never seen" bit for bit in {{BiNormalExactPctUserWiki}}% of the one-user
deletions on Wikipedia and in {{BiNormalExactPctUsersWiki}}% of the {{CFG.USERS_BLOG}}-user ones ({{BiNormalExactPctAll}}%
across all {{BiTrialsAll}} deletions in the benchmark); with block-invariant memories it did so every time, taking
{{BiBlockOverPlainMed}}× as long as plain repair (median). On tgbl-coin, block-invariant repair reproduced replay exactly
in {{SbEqAll}}% of {{SbNAll}} timed deletions. That run measured its own times: the median deletion 1,000 steps back cost
{{SbExactMedThousand}} ms, replay {{SbReplayMedThousand}} ms (the blog's {{SrTinyExactMedThousand}} versus
{{SrTinyReplayMedThousand}} ms is the median over deletions whose cones are tiny). On block-invariant memories, plain repair
kept every one of the {{UbRunsAll}} user-level attacks at exactly {{UbExactAucMax}} and all {{LbRuns}} interaction-level
attacks at exactly {{LbExactAucMax}}. Bit-identity hinges on the kernel library and the thread count, so check it where you
serve the model; this cell does exactly that on the machine running the notebook.
""")
code("""
# Deletions of 1 user and of {{P.USERS_PER_TRIAL}} users at once ({{P.BLOCK_TRIALS}} each), every repair against a model that never saw the events.
rng = np.random.default_rng(2)
VARIANTS = {"normal": ("exact", "bexact", "replay"), "block": ("exact", "replay")}
rows = []
for kind, n_users in (("1 user", 1), ("{{P.USERS_PER_TRIAL}} users", {{P.USERS_PER_TRIAL}})):
    for trial in range({{P.BLOCK_TRIALS}}):
        gone = rng.choice(np.flatnonzero(returning), n_users, replace=False)
        D_req = win[torch.from_numpy(np.isin(src[win.numpy()], gone))]          # every event of these users since deployment
        row = {"kind": kind, "events": D_req.numel()}
        for mode, block in MODES.items():
            outcome = H.compare_repairs(model, ts, warm_m[mode], base_m[mode], jdel, D_req, VARIANTS[mode], block=block)
            for variant, r in outcome.items():                           # bit-identical flag, time, max difference
                row[f"{mode} {variant}"], row[f"{mode} {variant} ms"] = r["bit_identical"], r["ms"]
                row[f"{mode} {variant} diff"] = r["max_abs_diff"]
        rows.append(row)
bi = pd.DataFrame(rows)
summary = bi.groupby("kind", sort=False).agg(**{          # per request kind: how often bit-identical, median times
    "deletions": ("events", "size"), "events (median)": ("events", "median"),
    "plain: bit-identical": ("normal exact", "sum"), "bit-exact: bit-identical": ("normal bexact", "sum"),
    "block-invariant: bit-identical": ("block exact", "sum"), "plain: largest |diff|": ("normal exact diff", "max"),
    "plain: ms": ("normal exact ms", "median"), "bit-exact: ms": ("normal bexact ms", "median"),
    "block-invariant: ms": ("block exact ms", "median"), "replay: ms": ("normal replay ms", "median")})
print(f"block mode: largest |difference| of plain repair from never seen {bi['block exact diff'].max():.1e}; "
      f"replay bit-identical in {int(bi['block replay'].sum())} of {len(bi)}")
summary.round({c: 1 for c in summary.columns if c.endswith("ms")})
""")

# ================================================================================================ section 8: repeated requests
section("8")
md("""
## 8. Repeated requests
**Setup.** In practice requests keep coming. The next cell spreads {{P.R}} requests over the test period and assigns every
returning user to one of them at random. A request deletes all test events of its users that precede it, and a deleted
user does not reappear. The stream keeps flowing between requests, and each method maintains its own memory.

**What is recorded.** In the deployed world: the cost of every request under plain exact repair, bit-exact repair and a
replay of that request; the drift of plain repair away from bit-exact repair; and one batched replay of all requests at
the end. The attack, with {{P.SHADOWS_REP}} shadow streams, runs after the last request. In our full runs ({{CFG.R_BLOG}}
requests), it gave {{RrQStoreWiki}} on Wikipedia after log-only deletion, {{RrQExactWiki}} after exact repair and exactly
{{RrQBexactWiki}} after bit-exact repair.
""")
code("""
# {{P.R}} deletion requests spread over the test period; every returning user is assigned one of them at random.
R = {{P.R}}
requests = [round(r * ts.J / (R + 1)) for r in range(1, R + 1)]           # steps at which requests arrive
users_rep = H.user_candidates(S, ts, requests, K={{P.K_REP}}, seed=0)
deleted_per_request = np.bincount(users_rep.request[users_rep.y == 1], minlength=R).tolist()
print(f"requests at steps {requests}; deleted users per request: "
      f"{deleted_per_request}")
t0 = time.perf_counter()
audit_rep = H.DeletionAudit(model, S, ts, users_rep, requests, ["store", "exact", "bexact"], warm, store0)
leak_rep = audit_rep.run(shadows={{P.SHADOWS_REP}}, seed=0)   # audit after the final request
print(f"[{time.perf_counter() - t0:.0f} s]")
leak_rep.round(3)
""")
md("""
**The deployed world's log** (next cell). For each request: the node updates recomputed by each repair and its time; the
replay of the same request, which is bit-identical to bit-exact repair; and the float32 drift of plain repair from replay
after the request, i.e. the largest difference over all memory coordinates (it does not have to increase from one request
to the next, so the cell prints the maximum). The bar plot sums the work (node updates) over all requests, like the
top-left panel of the blog's Figure 11.

**What our full runs found.** On Wikipedia, plain repair drifted from replay by at most {{RrDriftWiki}} over its requests.
Whole-step bit-exact repair has no drift but costs {{RrBexactShareWiki}}% of replaying each request, while plain repair on
block-invariant memories has no drift either and keeps its {{RbExactShareWiki}}%. Over {{CFG.R_BLOG}} requests, exact
repair after each one did {{RrExactShareWiki}}% of the work of replaying after each one on Wikipedia, which is fewer
updates than one batched replay at the end ({{RrExactEachWiki}} against {{RrReplayBatchedWiki}}); on MOOC, where a few
hubs connect much of the stream, it did {{RrExactShareMooc}}%. Measured in seconds (the figure's top-right panel) the
advantage is smaller, since one repaired update costs more than one replayed update: on Wikipedia, repairing after each
request took {{RrSecExactEachWiki}} s in total, against {{RrSecReplayEachWiki}} s for replaying after each one and
{{RrSecBatchedWiki}} s for a single batched replay. On Reddit and MOOC, repair after each request took longer than replay
({{RrTimeShareExactReddit}}% and {{RrTimeShareExactMooc}}% of replay's time).
""")
code("""
# Every request's cost in the deployed world, the drift of plain repair, and the total work over all requests.
cost = audit_rep.cost_table()
br = audit_rep.log["batched_replay"]
work = {"replay at each request": cost["replay: updates"].sum(), "one batched replay at the end": br["recomputed"],
        "bit-exact repair, each request": cost["bexact: updates"].sum(),
        "exact repair, each request": cost["exact: updates"].sum()}
share = 100 * work["exact repair, each request"] / work["replay at each request"]
print(f"exact repair after each request does {share:.0f}% of the work of replaying after each one; one batched replay at "
      f"the end recomputes {br['recomputed']:,} updates (bit-identical to bit-exact repair: {br['bit_identical_to_bexact']})")
print(f"plain repair drifts from replay by up to {cost['max |exact - bexact|'].max():.1e} over the {R} requests "
      f"(replay = bit-exact repair, bit for bit, at every request: {bool(cost['replay = bexact (bits)'].all())})")
fig, ax = plt.subplots(figsize=(6.5, 2.3))
ax.barh(list(work)[::-1], list(work.values())[::-1], color=["#9ae6b4", "#276749", "#a0aec0", "#718096"])
ax.set_xlabel(f"node updates recomputed over {R} requests")
ax.set_title("Repeated requests: total work")
plt.show()
cost.round({c: 1 for c in cost.columns if c.endswith(": ms")})
""")

# ================================================================================================ section 9: DyGFormer
section("9")
md("""
## 9. A memory-free baseline: DyGFormer
**Why look at it.** A model without per-node memory forgets a deleted event the moment the event drops out of its
neighbour store, so it never needs a repair. DyGFormer (Yu et al., NeurIPS 2023; `lategraph/dygformer.py`) scores a link
(u, v) by feeding each endpoint's latest interactions (edge features, time gaps and a neighbour co-occurrence encoding),
split into patches, through a Transformer encoder.

**What the next cell does.** It builds DyGFormer with DyGLib's Wikipedia configuration (`CONFIG`), trains it for one epoch
on the first {{P.DYG_BATCHES}} training batches (deliberately short; the accuracy comparison further down relies on the
blog's fully trained runs), fills its history store and prints the model.
""")
code("""
# DyGFormer (no memory), configured as in DyGLib for Wikipedia and trained briefly: one epoch over the first
# {{P.DYG_BATCHES}} training batches with train_dygformer_short (scripts/train_dygformer.py's loop); TRAIN_DYGFORMER = False skips it.
from lategraph.dygformer import DyGFormer, HistoryStore, CONFIG
P_patch, L_seq = CONFIG["wikipedia"]                    # patch size and sequence length
TRAIN_DYGFORMER = True
if TRAIN_DYGFORMER:
    t0 = time.perf_counter()
    dyg, val_ap = H.train_dygformer_short(S, L_seq, P_patch, epochs=1, max_batches={{P.DYG_BATCHES}})
    print(f"DyGFormer after one epoch over {{P.DYG_BATCHES}} training batches: validation AP {val_ap:.3f} on the first 20 "
          f"validation batches ({time.perf_counter() - t0:.0f} s)")
else:
    torch.manual_seed(0)
    dyg = DyGFormer(S.msg_dim, L_seq, P_patch)                     # untrained, but just as costly to serve
dyg.eval()
hist = HistoryStore(S.src, S.dst, S.t, S.num_nodes, L_seq - 1)   # every node's recent interactions
hist.insert(torch.arange(S.test0))
print(dyg)
n_params = lambda net: sum(p.numel() for p in net.parameters())
print(f"sequence length {L_seq}, patch size {P_patch}: {n_params(dyg):,} parameters "
      f"(our TGN: {n_params(model):,})")
""")
md("""
**Serving cost** (next cell). For each of the first {{P.TIMING_BATCHES}} test steps, we time how long TGN (memory lookup,
one `TransformerConv` layer, the link predictor) and the DyGFormer above take to score the same batch: the step's queries,
each paired with its true item and {{P.N_NEG}} random items, as in the streaming evaluation. TGN times are medians of 9
runs and DyGFormer times single runs, so the ratio fluctuates between steps. For reference, our full runs measured
{{SvDygMsWiki}} ms (DyGFormer) against {{SvTgnMsWiki}} ms (TGN) per batch on Wikipedia, a ratio of
{{SvDygRatioMin}}–{{SvDygRatioMax}}× across our datasets.
""")
code("""
# How long TGN and DyGFormer take to score one batch of the same (query, candidate) pairs.
from lategraph.stream import warm_start
mem_tgn, store_tgn = warm_start(model, S, ts.table)      # TGN's memory and neighbour lists when the test period starts
rows = []
for j in range({{P.TIMING_BATCHES}}):
    qs, qc, now_j = H.serving_queries(S, ts, j, n_neg={{P.N_NEG}}, seed=j)   # (query, candidate) pairs of step j
    t_tgn = H.median_time(lambda: score_pairs(model, mem_tgn, store_tgn, ts.table, qs, qc, now_j), reps=9)   # quick, so take 9 runs
    t_dyg = H.median_time(lambda: H.dygformer_scores(dyg, hist, S, qs, qc, now_j), reps=1, warmup=j == 0)
    rows.append({"step": j, "pairs": qc.numel(), "TGN ms": 1e3 * t_tgn, "DyGFormer ms": 1e3 * t_dyg,
                 "DyGFormer / TGN": t_dyg / t_tgn})
pd.DataFrame(rows).set_index("step").round(1)
""")
md("""
**Accuracy against serving cost** (next cell; the blog's saved runs, via `saved_memfree_table`). For each dataset the
table shows TGN's test AP under both protocols, DyGFormer's test AP, the streaming MRR of the two models on identical
queries, and the serving times measured for the blog. On Wikipedia and Reddit DyGFormer is the best model, with test AP
{{PtDygWiki}} and {{PtDygReddit}} where TGN reaches {{PtCarriedGruWiki}} and {{PtCarriedGruReddit}} even with its
carried-over memory, and a streaming MRR of {{DqDygWiki}} against TGN's {{DqGruWiki}} on the same Wikipedia queries. On
MOOC it scores {{PtDygMooc}}, under TGN's carried-over {{PtCarriedGruMooc}}. The price is speed: every prediction reads a
long sequence of neighbours. So the choice is real. With the budget for a strong memory-free model, deletion is free; when
you need a memory model's speed, evaluate it on a rebuilt memory and repair it.
""")
code("""
# Accuracy and serving cost of TGN and DyGFormer in the blog post's saved runs (results/).
H.saved_memfree_table()
""")

# ================================================================================================ section 10: late events
section("10")
md("""
## 10. Late events: inserting into the past
**The problem.** An event has an occurrence time and an arrival time; it is **late** if it arrives after its own step was
processed. Putting it back into that step and repairing works exactly like a deletion, through `edit(insert=...)`.

**Simulated delays.** JODIE datasets record only one time per event, so we draw delays with a known ground truth
(`lategraph.delays.make_delays`, model `rand`: a fraction of the test events receives a log-normal delay).

**What the next cell does.** It draws the delays and runs the streaming evaluation (`lategraph.stream.evaluate_stream`) on
the first {{P.STREAM_STEPS}} test steps. Before each step is scored (MRR against random negatives), each **policy** builds
its memory from what it has received so far:
* `oracle`: every event on time (impossible in a real deployment);
* `exact`: insert late events into their own step and repair;
* `arrival`: apply late events when they arrive;
* `drop`: ignore late events;
* `buffer:1`: hold every event for one hour before applying it.

**What our full runs found** (five seeds). On Wikipedia, applying late events on arrival shifts the mean MRR by
{{ArrivalRelWiki}}% relative to exact repair while changing {{ArrivalTopChangeWiki}}% of the top-1 predictions, and a
one-hour buffer shifts it by {{BufOneRelWiki}}%. Repair is thus about keeping an exact record more than about accuracy.
""")
code("""
# Simulate arrival delays, then evaluate the late-event policies side by side on the first {{P.STREAM_STEPS}} test steps.
from lategraph.delays import make_delays, arrival_times
from lategraph.stream import make_setup, sample_negatives, Policy, evaluate_stream
delay = make_delays(S, "rand", seed=0)               # seconds of delay of every test event (0: on time)
arrival = arrival_times(S, delay)                    # when each event reaches the model
late = delay > 0
print(f"{late.mean():.1%} of the test events are delayed; median delay {np.median(delay[late]) / 3600:.1f} h")
setup = make_setup(S, arrival, bq={{P.BQ}}, max_steps={{P.STREAM_STEPS}})
negs_r, negs_h = sample_negatives(S, setup, seed=1234)                     # shared negatives, identical for all policies
mem0, st0 = warm_start(model, S, setup.table)
policies = [Policy(name, model, setup, mem0, st0) for name in ["oracle", "exact", "arrival", "drop", "buffer:1"]]
summary, _ = evaluate_stream(model, setup, policies, negs_r, negs_h, ref="exact", log=None)
late_tab = pd.DataFrame(summary["methods"]).T[["mrr", "cost_x_normal", "top1_agree", "sec"]]
late_tab.columns = ["MRR", "compute (x normal processing)", "top-1 same as exact", "seconds"]
late_tab.round(4)
""")

# ================================================================================================ section 11: contraction, explanations
section("11")
md(r"""
## 11. Two more analyses, in brief
**A memory that provably forgets small errors.** ε-repair ignores a change once it is small enough. Will the ignored errors
fade, or build up? They fade if every update pulls two memories closer by a factor $\rho < 1$: skipping changes no larger
than $r$ then costs at most $r/(1-\rho)$ in total. A trained TGN's GRU has no such guarantee. Our `ContractiveRNNCell`
(`lategraph/model.py`) has one, whatever the input:

$$s' = (1 - a)\odot s + a \odot \tanh(W[s \,\|\, p \,\|\, x \,\|\, \phi] + b), \qquad
\|W_{i,\text{memory}}\|_1 \le c, \quad a_i \ge a_{\min} \quad\Rightarrow\quad \rho = 1 - a_{\min}(1-c).$$

The cell takes the place of the GRU in PyG's `TGNMemory` (`memory.gru`). The next cell confirms the inequality on random
inputs with deliberately large weights, then trains a TGN that uses the cell for {{P.EPOCHS}} epochs. The guarantee costs
accuracy: {{CellMrrLossNineWiki}} MRR points on Wikipedia in our full runs.
""")
code("""
# The contractive cell: its contraction on random inputs (with large random weights), then a TGN trained with it.
from lategraph.model import ContractiveRNNCell
cell = ContractiveRNNCell(2 * 16 + 8, 16, a_min=0.2, c=0.5)
for weight in cell.parameters():
    torch.nn.init.normal_(weight, std=2.0)           # large weights, so the constraint must do the work
ratio = H.contraction_ratio(cell, d=16, x_dim=8)
print(f"rho of the cell = {cell.rho():.3f} (guaranteed <= 1 - a_min (1 - c) = {1 - 0.2 * 0.5:.2f}); "
      f"largest measured ratio {ratio.max():.3f}")
cmodel, cinfo = train_tgn(S, TGNConfig(updater="crnn", crnn_amin=0.2, crnn_c=0.5), epochs={{P.EPOCHS}}, seed=0,
                          threads={{P.THREADS}}, log=H.epoch_logger())
print(f"contractive TGN: validation AP {cinfo['best_val_ap']:.4f} (standard TGN: {info['best_val_ap']:.4f}); "
      f"its proven rho = {cmodel.memory.gru.rho():.3f}")
""")
md(r"""
**Checking the bound** (next cell). Over {{P.BOUND_TRIALS}} random deletions of a few events each, the cell runs ε-repair
on the contractive TGN while a repair hook carries an error budget forward step by step:
$b_n \leftarrow \rho \max(b_n, b_{partner})$ plus whatever change was skipped. Every node's actual error must stay within
its budget. In our full runs, δ-bounded repair (it skips a change only as long as the budget stays under δ) needed
{{CertRepairCostNineCell}}× the updates of exact repair. A caveat: the budget bounds how *far* the memory is from the exact
one, not how much an attacker can learn from it. After {{CFG.R_BLOG}} requests, the user-level attack still reached
{{RcQCertWiki}} following δ-bounded repair.
""")
code("""
# eps-repair on the contractive TGN, checking each node's error against b_n <- rho max(b_n, b_partner) + skipped change.
rho = cmodel.memory.gru.rho()
cwarm = H.new_memory(cmodel, ts)
cwarm.warmup(0, S.test0)
cbase = H.run_steps(H.new_memory(cmodel, ts).copy_state_from(cwarm), ts, 0, jdel)
cw, holds, ratios, rng = H.new_memory(cmodel, ts), [], [], np.random.default_rng(3)
for trial in range({{P.BOUND_TRIALS}}):
    d3 = torch.from_numpy(rng.choice(win.numpy(), 3, replace=False))
    cw.copy_state_from(cbase)                                # first the exact memory ...
    cw.edit(delete=d3)
    cw.repair("exact")
    exact_mem = cw.memory.clone()
    bound = torch.zeros(S.num_nodes)
    def hook(k, nodes, other, eid, skipped, skip_diff, mem_, lu_):
        \"\"\"Called by repair at every step it walks over: carry the error bound of the step's nodes forward.\"\"\"
        bound[nodes] = rho * torch.maximum(bound[nodes], bound[other]) + skip_diff
    cw.copy_state_from(cbase)                                # ... then the cheap repair and its bound
    cw.edit(delete=d3)
    cw.repair("eps", eps=0.2, hook=hook)
    err = (cw.memory - exact_mem).abs().amax(1)
    holds.append(bool((err <= bound + 1e-6).all()))
    if err.max() > 0:
        ratios.append(float(bound.max() / err.max()))
print(f"the proven bound held in {np.mean(holds):.0%} of {len(holds)} trials; median bound / true worst error = "
      f"{np.median(ratios) if ratios else float('nan'):.1f}")
""")
md("""
**Exact counterfactual explanations.** With exact repair, the question "what if this event had never happened?" has an
exact and cheap answer. The next cell takes up to {{P.N_EXPLAIN}} predictions from the last full test step, restricted to
users with at least {{P.EXPLAIN_EVENTS}} earlier test events. For each one, it deletes the user's {{P.EXPLAIN_EVENTS}} most
recent events one at a time and records how much the score changes (`explain_prediction`, which accounts for both the
repaired memory and the neighbour list). These influences are compared with the attention weights of `TransformerConv`,
which only cover the last {{CFG.NEIGHBORS}} events. In the blog, the event with the highest attention was the most
influential one in just {{AttTopOneTotalWiki}}% of the Wikipedia predictions (random choice: {{AttTopOneChanceWiki}}%), so
attention says little about why a memory model predicts what it does. With fewer predictions than the blog's three seeds
and a model trained for only {{P.EPOCHS}} epochs, the share printed here may differ.
""")
code("""
# Exact counterfactual explanations of predictions in the last full test step: delete each of the user's last events in turn.
j0 = ts.J - 2                                                     # (step ts.J - 1 only holds the leftover events)
base_j0 = H.run_steps(H.new_memory(model, ts).copy_state_from(warm), ts, 0, j0)    # journaled memory just before step j0
store_j0 = store0.clone()
store_j0.insert(ts.window(j0))
user_ev = {}
for e in ts.window(j0).tolist():
    user_ev.setdefault(int(S.src[e]), []).append(e)                # each user's test events before step j0
queries = [e for e in ts.events[j0].tolist() if len(user_ev.get(int(S.src[e]), [])) >= {{P.EXPLAIN_EVENTS}}][:{{P.N_EXPLAIN}}]
res = []
for e in queries:
    u, v = int(S.src[e]), int(S.dst[e])
    recent = user_ev[u][-{{P.EXPLAIN_EVENTS}}:]                     # the user's last events: the candidate explanations
    infl, att = H.explain_prediction(model, base_j0, store_j0, ts.table, u, v, int(ts.grid.T[j0]), recent)
    res.append(H.explanation_summary(infl, att))
rhos = [r[1] for r in res if r[1] is not None]
top1 = [r[2] for r in res if r[2] is not None]
print(f"{len(queries)} predictions: {np.mean([r[0] for r in res]):.0%} of the influence comes from events attention never "
      f"sees; median Spearman(attention, influence) {np.median(rhos):+.2f}; the most-attended event is the most influential "
      f"one in {np.mean(top1):.0%} of them")
""")

# ================================================================================================ section 12: the saved results
section("12")
md("""
## 12. Every result of the blog post, from the saved results
**Where the numbers come from.** Each experiment behind the blog saved one small JSON file per run in `results/`.
`scripts/make_numbers_final.py` and `scripts/make_numbers_final2.py` condensed those files into the numbers quoted in the
blog (`report/numbers.json`, `report/numbers2.json`).

**What the following cells do.** The next cell loads both number files. Each later cell redraws one result figure of the
blog with the exact function that produced it (`scripts/make_figures_final.py` or `scripts/make_figures_final2.py`;
`blog_figure` displays instead of saving) and tabulates the numbers behind it (`macro_table`; "-" marks a run that was not
done). The text above each figure names the script that ran the full experiment and its job list in `scripts/jobs/`
(launched with `scripts/jobs/jobrunner.py <list> <parallel jobs> <name>`; the README gives the order).
""")
code("""
# Load the blog's numbers: report/numbers.json (make_numbers_final.py) and report/numbers2.json (make_numbers_final2.py).
N = {}
for name in ("numbers.json", "numbers2.json"):
    N.update(json.load(open(os.path.join(CODE_DIR, "report", name))))
DS = {"Wikipedia": "Wiki", "Reddit": "Reddit", "MOOC": "Mooc", "LastFM": "Lastfm"}       # dataset parts of macro names
runs = ["lira", "lira_users", "lira_users_rep", "blockinv", "test_ap", "test_ap_carried", "dygformer", "serving", "serving_v2",
        "bench_age"]
is_run = lambda f: f.endswith(".json") and not f.endswith("_smoke.json") and not f.startswith("debug_")   # skip smoke-test files
print(f"{len(N):,} numbers; result files per experiment:",
      {d: sum(map(is_run, os.listdir(os.path.join(CODE_DIR, "results", d)))) for d in runs})
""")
md("""
**Blog Figure 2: the data.** Redrawn by `data_activity` (`scripts/make_figures_final2.py`) from
`report/data_activity.json`, which stores the curves computed from the raw data when the blog was built; this way the
notebook does not need to download Reddit, MOOC and LastFM. The table repeats the medians quoted in the blog.
""")
code("""
# Blog Figure 2, drawn by data_activity in scripts/make_figures_final2.py; table: test-period activity of users and items.
H.blog_figure("data_activity")
H.macro_table(N, "{r}{c}", {"median events of an active user": "DsUserMedTest", "median events of an item": "DsItemMedTest",
                            "fewest events of an item": "DsItemMinTest"}, DS)
""")
md("""
**Blog Figure 5: deleting interactions.** Redrawn by `deletion_lira` (`scripts/make_figures_final.py`). The tables give the
likelihood-ratio AUC behind each dot, from the scores and from the memories, with one row per deletion method and one
column per dataset (`macro_table`). Full experiment: `scripts/run_lira.py`, which runs the likelihood-ratio test and also
reports the raw score that the blog uses as its naive check, through `scripts/jobs/final_exp_jobs.txt`; the weaker and the
delayed attacker through `final_lira_know_jobs.txt` and `final_lira_after_jobs.txt`.
""")
code("""
# Blog Figure 5, drawn by deletion_lira in scripts/make_figures_final.py, and the likelihood-ratio AUCs it plots.
H.blog_figure("deletion_lira")
M = {"log-only": "Store", "reset": "Reset", "learned restart": "Restart", "1-hop rebuild": "Khop", "eps-repair": "Eps",
     "exact repair": "Exact"}
D5 = {**DS, "tgbl-review": "Review"}
pd.concat({"LiRA on scores": H.macro_table(N, "LiraQ{r}{c}", M, D5),
           "LiRA on memories": H.macro_table(N, "LiraW{r}{c}", M, D5)}, axis=1)
""")
md("""
**Blog Figure 6: deleting users.** Redrawn by `user_level` (`scripts/make_figures_final2.py`): how detectable users are
after all their activity since deployment is deleted. The tables list the AUCs and the true-positive rate at a 1%
false-positive rate for every method and dataset. Full experiment: `scripts/run_lira_users.py` through
`scripts/jobs/final2_users_jobs.txt`.
""")
code("""
# Blog Figure 6, drawn by user_level in scripts/make_figures_final2.py, with its numbers.
H.blog_figure("user_level")
MU = {**M, "bit-exact repair": "Bexact"}
pd.concat({"LiRA on scores": H.macro_table(N, "UlQ{r}{c}", MU, DS),
           "LiRA on memories": H.macro_table(N, "UlW{r}{c}", MU, DS),
           "TPR at 1% FPR (%)": H.macro_table(N, "UlTpr{r}{c}", MU, DS)}, axis=1)
""")
md("""
**Blog Figure 9 and Table 3: block-invariant updates.** Redrawn by `blockinv` (`scripts/make_figures_final2.py`): the share
of deletions whose repaired memory matches the never-seen memory bit for bit, under the laptop's math library and under
Intel's MKL for the same deletions (`results/blockinv_mkl`), plus the median time per request. The tables break the shares
down by kind of request and dataset, reproduce the blog's Table 3 (per method, the median over the four datasets of each
dataset's median time), and give the times on Wikipedia alone. Full experiments: `scripts/run_blockinv.py` through
`scripts/jobs/final2_blockinv_jobs.txt` (MKL: `final2_blockinv_mkl_jobs.txt`); attacks on block-invariant memories through
`final2_lira_block_jobs.txt` (`scripts/run_lira.py --block 64`) and the `--block 64` jobs in `final2_users_jobs.txt` and
`final2_repeated_jobs.txt`.
""")
code("""
# Blog Figure 9 and Table 3, drawn by blockinv in scripts/make_figures_final2.py, with their numbers.
H.blog_figure("blockinv")
KIND = {"1 event": "Event", "2-10 events": "Events", "1 user": "User", "50 users": "Users"}
VAR = {"plain": "NormalExact", "bit-exact": "NormalBexact", "block-invariant": "BlockExact", "replay": "Replay"}
pd.concat({"plain repair bit-identical (%)": H.macro_table(N, "BiNormalExactPct{r}{c}", KIND, DS),
           "block-invariant bit-identical (%)": H.macro_table(N, "BiBlockExactPct{r}{c}", KIND, DS),
           "median ms, blog Table 3 (median over datasets)": H.macro_table(N, "BiMs{c}{r}All", KIND, VAR),
           "median ms on Wikipedia": H.macro_table(N, "BiMs{c}{r}Wiki", KIND, VAR)}, axis=1)
""")
md("""
**Blog Figure 10: repair against replay as edits age.** `repair_age` (`scripts/make_figures_final.py`) plots, for single
edits, how many times longer rolling back and replaying takes than exact repair, with the median over edits that recompute
at least one update drawn as a line. The table is the blog's tgbl-coin benchmark: median milliseconds of single deletions
at increasing distances into the past, over all {{SrNThousand}} deletions per distance for ordinary memories, and for
block-invariant memories from a separate run with its own timings and fewer deletions per distance. (The blog's
{{SrTinyExactMedThousand}} against {{SrTinyReplayMedThousand}} ms, 1,000 steps back, is the median over the
{{SrTinyThousand}} deletions with tiny cones.) Where it comes from: `scripts/bench_age.py` (command in the README; run it on
an otherwise idle machine) and, for tgbl-coin, `scripts/scale_study.py` with `scripts/jobs/scale_exp_jobs.txt` (run after
`scale_train_jobs.txt`), re-timed with `scripts/scale_retime.py`; `scripts/scale_blockinv.py` produced the block-invariant
columns.
""")
code("""
# Blog Figure 10, drawn by repair_age in scripts/make_figures_final.py; table: median ms of single tgbl-coin deletions by age.
H.blog_figure("repair_age")
AGE = {"newest step": "One", "10 steps back": "Ten", "100 steps back": "Hundred", "1,000 steps back": "Thousand",
       "10,000 steps back": "TenThousand"}
H.macro_table(N, "{c}Med{r}", AGE, {"exact repair": "SrExact", "bit-exact repair": "SrBexact", "replay": "SrReplay",
                                    "block-invariant exact repair": "SbExact", "replay (block-invariant)": "SbReplay"})
""")
md("""
**Blog Figure 11: {{CFG.R_BLOG}} requests in a row.** Redrawn by `repeated` (`scripts/make_figures_final2.py`): total work
over all requests (top left) and wall-clock time (top right), each relative to replaying the stream after every request,
and the attack after the final request (bottom). The table adds the totals, the times, how much one batched replay saves
over replaying after each request, and the largest float32 drift of plain repair. Full experiment:
`scripts/run_lira_users.py --requests 8` through `scripts/jobs/final2_repeated_jobs.txt`.
""")
code("""
# Blog Figure 11, drawn by repeated in scripts/make_figures_final2.py, with its numbers.
H.blog_figure("repeated")
RQ = {"exact repair, each request (updates)": "ExactEach", "exact repair (% of replaying each time)": "ExactShare",
      "bit-exact repair (% of replaying each time)": "BexactShare", "replay at each request (updates)": "ReplayEach",
      "one batched replay (updates)": "ReplayBatched", "batched replay gain (x)": "BatchGain",
      "exact repair, each request (s)": "SecExactEach", "replay at each request (s)": "SecReplayEach",
      "one batched replay (s)": "SecBatched", "exact repair (% of replay's time)": "TimeShareExact",
      "drift of plain repair": "Drift",
      "AUC after log-only deletion": "QStore", "AUC after exact repair": "QExact", "AUC after bit-exact repair": "QBexact"}
H.macro_table(N, "Rr{r}{c}", RQ, {k: v for k, v in DS.items() if k != "LastFM"})
""")
md("""
**Blog Figure 12: two memory protocols.** `protocols` (`scripts/make_figures_final2.py`) plots test AP with a memory
carried over from training (hollow) and a memory rebuilt from the history with the final weights (filled). The tables give
both values and their gap per model and dataset, in AP points; the gap is computed before rounding, which can make it
differ by 0.1 from the gap between the rounded values. Memory-free models have only one protocol. The contractive
state-space memory (`ContractiveSSMCell` in `lategraph/model.py`, run names `tgn_*_ssm0.9c0.8`) is a selective
state-space model, a different cell from the `ContractiveRNNCell` trained in Section 11. Where the numbers come from:
`scripts/eval_test_ap.py` (rebuilt memory by default, `--carried` for the carried-over one, `--order train` for training
order) on the trained checkpoints, through job lists such as `scripts/jobs/ext_jobs16.txt`, `ext_jobs23.txt` and
`ext_v3_jobs1.txt`; the runs with PyG's two TGN fixes (`scripts/pyg_fixes/`) through `final2_pygfixed_jobs.txt`.
""")
code("""
# Blog Figure 12, drawn by protocols in scripts/make_figures_final2.py, with the test APs it plots.
H.blog_figure("protocols")
MOD = {"TGN": "Gru", "JODIE": "Jodie", "TGN, contractive SSM memory": "Ssm", "GraphMixer-style": "Mixer",
       "memory-free control": "Nomem"}
pd.concat({"carried over": H.macro_table(N, "PtCarried{r}{c}", MOD, DS),
           "rebuilt": H.macro_table(N, "PtRebuilt{r}{c}", MOD, DS),
           "gap (points)": H.macro_table(N, "PtGap{r}{c}", MOD, DS)}, axis=1)
""")
md("""
**Blog Figure 13: accuracy against serving cost.** `memfree` (`scripts/make_figures_final2.py`) plots test AP against the
time needed to score one batch of queries (log scale) for TGN, with a carried-over (hollow) or rebuilt (filled) memory, and
for the GraphMixer-style model, our memory-free control and DyGFormer. The table holds the per-dataset numbers of the
blog's Section 8. Where they come from: `scripts/train_dygformer.py` (job list `scripts/jobs/final2_dygformer_jobs.txt`)
trained DyGFormer, `scripts/dygformer_same_queries.py` computed the MRR on identical queries, and
`scripts/serving_latency.py` measured the serving times, stored in `results/serving_v2` for Wikipedia and MOOC (timed again
together with the GraphMixer-style model reported in the blog) and in `results/serving` for Reddit.
""")
code("""
# Blog Figure 13, drawn by memfree in scripts/make_figures_final2.py, with its numbers.
H.blog_figure("memfree")
MF = {"DyGFormer test AP": "PtDyg", "TGN test AP (rebuilt)": "PtRebuiltGru", "DyGFormer MRR (same queries)": "DqDyg",
      "TGN MRR (same queries)": "DqGru", "TGN ms per batch": "SvTgnMs", "DyGFormer ms per batch": "SvDygMs",
      "DyGFormer / TGN time (x)": "SvDygRatio", "GraphMixer-style / TGN time (x)": "SvMixerRatio"}
H.macro_table(N, "{r}{c}", MF, {k: v for k, v in DS.items() if k != "LastFM"})
""")
md("""
**Blog Figure 15: late events.** Redrawn by `late_policies` (`scripts/make_figures_final.py`), one row per policy: how
many top-1 predictions disagree with exact repair, and the compute. The table gives each policy's MRR change relative to
exact repair (%), plus, for applying late events on arrival, the share of top-1 predictions that disagree with exact
repair. Full experiment: `scripts/run_stream.py` through `scripts/jobs/final_exp_jobs.txt`.
""")
code("""
# Blog Figure 15, drawn by late_policies in scripts/make_figures_final.py; table: MRR change against exact repair (%).
H.blog_figure("late_policies")
LP = {"apply on arrival": "ArrivalRel", "one-hour buffer": "BufOneRel", "eps-repair": "EpsRel",
      "apply on arrival: top-1 predictions changed (%)": "ArrivalTopChange"}
H.macro_table(N, "{r}{c}", LP, {**DS, "tgbl-review": "Review"})
""")
md("""
**Blog Figure 16: attention against exact counterfactuals.** Redrawn by `attention` (`scripts/make_figures_final.py`) from
`results/influence/attention_vs_channels.json`: how often the neighbour with the highest attention is also the event with
the largest influence. The table lists these shares in %. Full experiment: `scripts/analyze_influence.py`.
""")
code("""
# Blog Figure 16, drawn by attention in scripts/make_figures_final.py; table: % of predictions whose most-attended event
# is also the most influential (all channels, the neighbour list only, a random pick from the list).
H.blog_figure("attention")
H.macro_table(N, "AttTopOne{r}{c}", {"all of the influence": "Total", "the neighbour list only": "List", "a random pick": "Chance"},
              {"Wikipedia": "Wiki", "Reddit": "Reddit", "MOOC": "Mooc"})
""")
# ================================================================================================ section 13: full settings
section("13")
md("""
## 13. Four results of the blog at full settings
**Why.** Sections 2–11 use small versions of the experiments. The next cell repeats four of the blog's results at full
scale with the blog's own scripts, on Wikipedia with seed 0:
1. `scripts/train_tgn.py` trains the TGN exactly as for the blog ({{CFG.EPOCHS_BLOG}} epochs);
2. `scripts/run_lira_users.py` deletes all post-deployment activity of {{CFG.K_BLOG}} returning users and audits them
   against {{CFG.K_BLOG}} users whose post-deployment activity never happened (blog Section 3.3);
3. `scripts/run_lira.py` audits deleted interactions (blog Section 3.2); both audits use {{CFG.SHADOWS_BLOG}} shadow
   streams;
4. `scripts/run_blockinv.py` redoes the block-invariance experiment (blog Section 5: random deletions of one event, 2–10
   events, one user and 50 users, each checked bit for bit against a model that never saw them), and
   `scripts/eval_test_ap.py` measures the new TGN's test AP under both memory protocols (blog Section 7).

Everything happens in a copy of the repository with a separate checkpoint folder, so the saved results are not touched.
The table sets this run beside the blog's saved run with the same seed (seed 0). The blog reports means over seeds, so its
figures can differ from seed 0 (the Wikipedia protocol gap of {{PtGapGruWiki}} points is a mean over {{PtSeedsGruWiki}}
seeds).

**What to expect.** With {{P.THREADS}} CPU threads, training is not bit-reproducible, so the audit AUCs land near the
blog's rather than on them (the learned restart is skipped: it needs a separately trained model,
`scripts/train_restarter.py`). Whether *plain* repair comes out bit-identical depends on the math library, so compare it
with the blog's run on the same library (the laptop's default, or Intel's MKL on Colab); bit-exact and block-invariant
repair are bit-identical in every deletion on both. This is the slowest cell, so on Colab it runs only after you set
`FULL_RUN = True` (the saved outputs come from the laptop, where it ran); on other machines, set `FULL_RUN = False` to
skip it.
""")
code("""
# Rerun four blog results at full settings with the blog's own scripts, in a copy of the repository: train the TGN,
# run the user-level and interaction-level audits and the block-invariance experiment, measure the test AP under both
# memory protocols, and set this run beside the blog's.
import shutil, tempfile
from pathlib import Path
FULL_RUN = "google.colab" not in sys.modules           # off on Colab: set it to True there to rerun the four results
if FULL_RUN:
    work = Path(tempfile.mkdtemp(prefix="lategraph_full_"))
    shutil.copytree(CODE_DIR, work / "repo", ignore=shutil.ignore_patterns("results", "notebooks", ".git"))
    (work / "repo" / "results").mkdir()
    home = work / "home"                                       # separate checkpoints; the downloaded data are reused
    home.mkdir()
    (home / "data").symlink_to(Path(os.environ.get("LATEGRAPH_HOME", Path.home() / ".cache" / "lategraph")) / "data")
    env = dict(os.environ, LATEGRAPH_HOME=str(home))
    t0 = time.perf_counter()
    run_of = ["--data", "wikipedia", "--seed", "0", "--threads", "{{P.THREADS}}"]   # same dataset and seed as the blog's run
    audit = ["--model", "tgn_wikipedia_s0", "--shadows", "{{CFG.SHADOWS_BLOG}}"]
    jobs = (["scripts/train_tgn.py", *run_of],
            ["scripts/run_lira_users.py", *run_of, *audit],
            ["scripts/run_lira.py", *run_of, *audit, "--methods", "store,reset,khop:1,eps:0.05,exact"],
            ["scripts/run_blockinv.py", *run_of],
            ["scripts/eval_test_ap.py", "--models", "tgn_wikipedia_s0", "--threads", "{{P.THREADS}}"],
            ["scripts/eval_test_ap.py", "--models", "tgn_wikipedia_s0", "--threads", "{{P.THREADS}}", "--carried"])
    for cmd in jobs:
        done = subprocess.run([sys.executable, *cmd], cwd=work / "repo", env=env, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"{cmd[0]} failed:\\n{done.stdout[-1500:]}{done.stderr[-1500:]}")
    new = lambda *f: json.load(open(work / "repo" / "results" / Path(*f)))      # result files of this run
    old = lambda *f: json.load(open(Path(CODE_DIR) / "results" / Path(*f)))     # the blog's saved result files
    method = {"store": "log-only", "reset": "reset", "khop:1": "1-hop rebuild", "eps:0.05": "ε-repair",
              "exact": "exact repair", "bexact": "bit-exact repair"}
    rows = {}
    for what, f in (("users", ("lira_users", "lira_users_wikipedia_s0.json")),
                    ("interactions", ("lira", "lira_tgn_wikipedia_s0_p0.json"))):
        mine, blog = new(*f), old(*f)
        for m in method:
            if m in mine["methods"] and m in blog["methods"]:
                rows[(f"audit AUC, deleting {what}", method[m])] = (mine["methods"][m]["logit"]["auc"],
                                                                    blog["methods"][m]["logit"]["auc"], None)
    a = new("blockinv", "blockinv_wikipedia_s0.json")
    b = old("blockinv", "blockinv_wikipedia_s0.json")
    c = old("blockinv_mkl", "blockinv_wikipedia_s0.json")
    share = lambda run, variant: 100 * np.mean([t[variant]["bit_identical"] for t in run["trials"]])   # % of deletions
    for variant, label in (("normal|exact", "plain exact repair"), ("normal|bexact", "bit-exact repair"),
                           ("block|exact", "block-invariant exact repair")):
        rows[("% bit-identical to never seen", label)] = (share(a, variant), share(b, variant), share(c, variant))
    ap = {f: (new(f, "tgn_wikipedia_s0.json")["test_ap"], old(f, "tgn_wikipedia_s0.json")["test_ap"])
          for f in ("test_ap_carried", "test_ap")}                     # test AP under both memory protocols (blog Section 7)
    rows[("test AP of this TGN", "memory carried over")] = (*ap["test_ap_carried"], None)
    rows[("test AP of this TGN", "memory rebuilt")] = (*ap["test_ap"], None)
    rows[("test AP of this TGN", "gap (points)")] = tuple(100 * (c_ - r_) for c_, r_ in zip(ap["test_ap_carried"], ap["test_ap"])) + (None,)
    full = pd.DataFrame(rows, index=["this run", "the blog's run (laptop BLAS)", "the blog's run (Intel MKL)"]).T
    library = "Intel MKL" if a["env"]["blas"] == "mkl" else "the default BLAS"
    print(f"[{time.perf_counter() - t0:.0f} s] {len(a['trials'])} deletions in the block-invariance experiment; this run's "
          f"math library: {library} (PyTorch {a['env']['torch']}). Audit AUCs: 0.5 means no trace; the blog's "
          f"audits have no MKL run (the MKL column is the block-invariance experiment only)")
    shutil.rmtree(work)
full.round(3) if FULL_RUN else "FULL_RUN = False: skipped (set FULL_RUN = True above to rerun the four results)"
""")
md("""
## Takeaways
* **Deleting from the log is not deleting from the model.** A temporal GNN's memory still reveals interactions and whole
  users that were removed from the log (Section 6), and resets or learned restarts only swap that trace for one of their
  own.
* **Repairing the dependency cone exactly removes the trace** (Sections 5–6). Plain repair may leave a float32 residue in
  the last bits, and recomputing whole steps is bit-exact but approaches the cost of a replay for large or old requests,
  whereas **block-invariant updates give bit-exact results for roughly the cost of plain repair** (Section 7).
* **Let the cone decide** (Sections 5 and 8). Urgent, recent requests on sparse graphs are cheapest to repair; requests
  that touch hubs or old events, large batches, and anything that can wait are cheaper as one batched replay.
* **Measure the memory you deploy** (rebuilt, not carried over; Section 4), and weigh memory models against strong
  memory-free models, which forget for free but are much slower to serve (Section 9).

**Limitations.** The results assume frozen weights; erasing events from trained weights is another problem. Every timing
was taken on one laptop CPU. Block invariance is a property of the kernel library, so test it on the serving machine. An
attacker who knows every other event is an audit tool, not a realistic adversary.

**References.** Rossi et al. (TGN, 2020); Kumar et al. (JODIE, KDD 2019); Trivedi et al. (DyRep, ICLR 2019); Carlini et al.
(LiRA, IEEE S&P 2022); Zhang et al. (TIGER, WWW 2023); Yu et al. (DyGFormer, NeurIPS 2023); Cong et al. (GraphMixer, ICLR
2023); Huang et al. (TGB, NeurIPS 2023); Miller & Hardt (Stable recurrent models, ICLR 2019); Jain & Wallace (Attention is
not explanation, NAACL 2019); He and Thinking Machines Lab (Defeating nondeterminism in LLM inference, 2025); Fey & Lenssen
(PyG, 2019); Zhao et al. (CoRun: padding for deterministic LLM inference, 2026).
""")


# ------------------------------------------------------------------------------------------------ writing and baking
def write(path=OUT):
    """Write the notebook to ``path`` without any outputs."""
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = cells
    notebook["metadata"] = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"},
                            "language_info": {"name": "python"}}
    nbf.write(notebook, path)
    print(f"wrote {path} ({len(cells)} cells, {len(sections)} of them code)")


def fresh_note() -> str:
    """How long the most recent run of the notebook in a fresh x86-64 environment took, read from the JSON record
    (keys torch, date, minutes and, if the notebook has changed since, ``before``: what was added later) named by the
    environment variable LATEGRAPH_FRESH_CHECK; without such a record, a general hint."""
    record_file = Path(os.environ["LATEGRAPH_FRESH_CHECK"]) if os.environ.get("LATEGRAPH_FRESH_CHECK") else None
    if record_file is None or not record_file.exists():
        return "expect the whole notebook to take several times longer there."
    record = json.load(open(record_file))
    minutes = 5 * round(record["minutes"] / 5)
    since = f", before {record['before']}" if record.get("before") else ""
    return (f"in our last test in a fresh x86-64 environment with Intel's MKL (PyTorch {record['torch']}, in x86-64 "
            f"emulation, on {record['date']}{since}), the whole notebook, Section 13 included, took about {minutes} "
            f"minutes; Colab's own CPUs were not tested.")


def bake(path=OUT):
    """Run every code cell with notebooks/bake_outputs.py (which stores the outputs in the notebook), time each cell,
    and write the runtime of each section into the summary cell of the baked notebook.

    bake_outputs.py prints a line whenever a cell finishes, and the time between two such lines on time.monotonic()
    is the running time of the cell. On a laptop this clock pauses while the machine sleeps, so a sleep during the
    bake is not counted (the baker's own wall-clock seconds would include it; the difference is printed)."""
    threads = str(P["THREADS"])                     # also for the BLAS and OpenMP thread pools, not only torch's threads
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
               OPENBLAS_NUM_THREADS=threads)        # for other BLAS libraries, set their variable in the calling shell
    baker = subprocess.Popen([sys.executable, str(HERE / "bake_outputs.py"), str(path), str(path), str(REPO)], cwd=REPO,
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    cell_sec, cell_wall, finished = {}, {}, False
    previous = time.monotonic()
    for line in baker.stdout:
        print(line, end="", flush=True)
        done = re.match(r"cell (\d+): \d+ outputs, (\d+)s", line)
        if done:
            now = time.monotonic()
            cell_sec[int(done.group(1))], cell_wall[int(done.group(1))] = now - previous, int(done.group(2))
            previous = now
        finished = finished or line.startswith("all ")
    if baker.wait() != 0 or not finished or len(cell_sec) != len(sections):
        sys.exit("baking failed (see the log above)")
    per_section = {}
    for i, name in enumerate(sections, 1):
        per_section[name] = per_section.get(name, 0.0) + cell_sec[i]
    total = sum(cell_sec.values())
    order = sorted(per_section, key=int)
    table = ("| section | " + " | ".join(order) + " | total |\n|" + "---|" * (len(order) + 2) + "\n| seconds | "
             + " | ".join(f"{per_section[s]:.0f}" if per_section[s] >= 0.5 else "< 1" for s in order) + f" | {total:.0f} |")
    runtime = (f"About **{max(1, round(total / 60))} minutes** of computation on a laptop CPU ({P['THREADS']} "
               f"threads), measured when the saved outputs were baked on "
               f"{datetime.date.today():%Y-%m-%d}, with the Wikipedia data already on disk. A fresh Colab CPU runtime first "
               f"installs PyG, clones the repository and downloads the JODIE Wikipedia CSV from SNAP (Section 2), and its CPU "
               f"is slower: {fresh_note()} Section 13 takes the longest, so on Colab it is skipped unless you set `FULL_RUN = True` "
               f"there. Seconds "
               f"per section on the laptop:\n\n{table}")
    notebook = nbf.read(path, as_version=4)
    notebook.cells[0].source = fill(SUMMARY, runtime).strip()
    nbf.write(notebook, path)
    slept = max(0, sum(cell_wall.values()) - total)
    print(f"runtime written into section 0: { {s: round(v, 1) for s, v in per_section.items()} } (total {total:.0f} s; the "
          f"baker's wall clock: {sum(cell_wall.values())} s, so about {slept:.0f} s of system sleep "
          f"were left out)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build (and with --bake also run) the final project's Colab notebook.")
    parser.add_argument("--bake", action="store_true", help="also run every code cell and keep the outputs (bake_outputs.py)")
    arguments = parser.parse_args()
    write()
    if arguments.bake:
        bake()
