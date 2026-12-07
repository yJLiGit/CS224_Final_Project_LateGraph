# LateGraph: exact repair of temporal-GNN memory after a data deletion

Course project for Stanford CS224W (Fall 2026) by Yijin Li and Lexi Zhou. Our Colab notebook is
[`notebooks/LateGraph_final.ipynb`](notebooks/LateGraph_final.ipynb)
([open in Colab](https://colab.research.google.com/github/yJLiGit/CS224_Final_Project_LateGraph/blob/main/notebooks/LateGraph_final.ipynb)).

Temporal GNNs with a memory (TGN, JODIE, DyRep) maintain one vector per node and refresh it with every event. Removing a
user's rows from the event log after a deletion request does not remove the user from those vectors: each later update
that read an affected memory still carries the deleted events (we call these updates the deletion's *dependency cone*),
and a likelihood-ratio attack can detect them. This repository contains an exact repair of the memory, measurements of
what every repair method leaks and what it costs, and a script that re-derives every reported number.

## Contents

* **`RetroactiveTGNMemory`** (`lategraph/memory.py`), a subclass of PyG's `TGNMemory`. It can delete, insert and amend
  past events and then repair the memory in several ways: **exactly**, by recomputing only the cone from a journal of
  saved states, with a **step index** so that only the steps the cone reaches are visited; bit-exactly, by recomputing
  whole steps (`batch_exact=True`); approximately (ε-repair); or, for a contractive memory, within a proven tolerance
  (δ-bounded repair).
* **`BlockInvariantTGNMemory`** (`lategraph/blockinv.py`). Every memory update runs in calls padded to a multiple of 64
  rows, which makes plain exact repair bit-identical to a model that never saw the deleted events, even in float32, for
  about the cost of plain repair. Tested in `tests/test_blockinv.py` and checked with two math libraries: the laptop's
  default BLAS and Intel's MKL on x86-64 (`results/blockinv_mkl`).
* **More memory models:** JODIE, **DyRep** (`lategraph/dyrep.py`, with a journal and an exact repair of its own), the
  contractive cells (`lategraph/model.py`), and DyGFormer, which has no memory (`lategraph/dygformer.py`).
* **`TimeOrderedNeighborStore`** (`lategraph/neighbors.py`): a store of each node's last k neighbours, ordered by
  occurrence time, that supports deletion and is called like PyG's `LastNeighborLoader`.
* **Experiments** (`scripts/`): the leak after deleting interactions (`run_lira.py`, a likelihood-ratio attack with
  counterfactual shadow streams), whole users and repeated requests (`run_lira_users.py`); block invariance
  (`run_blockinv.py`, `scale_blockinv.py`); exactness; repair cost by the age of the edit and at scale (tgbl-coin, 22.8M
  events); the two protocols for evaluating the memory (`eval_test_ap.py`); DyGFormer (`train_dygformer.py`); 13 policies
  for late events; and exact explanations.
* **`scripts/pyg_fixes/`:** two bugs we found in PyG 2.8.1's TGN code (`LastNeighborLoader.insert`, behind the open issue
  pyg-team/pytorch_geometric#10100, and the fallback of `scatter_argmax`), patches for both, and a script that measures
  test AP again with the fixes applied.

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10 or newer (we use 3.12)
pip install -r requirements.txt
pytest -q tests/                                        # unit tests on synthetic data: no download, about 15 s
python scripts/prepare_data.py                          # downloads the datasets (about 5 GB) to ~/.cache/lategraph
```

Deleting a user's events from the memory of a trained TGN (`tests/test_readme_example.py` runs this block exactly as
written):

```python
from lategraph.blockinv import BlockInvariantTGNMemory
mem = BlockInvariantTGNMemory.from_trained(tgn.memory, events) # copies the weights of the trained TGNMemory
mem.warmup(0, stream.test0)                                    # replays the history in time order
mem.advance(step_events)                                       # processes one step of the stream, journaled
mem.edit(delete=user_events)                                   # the request: remove these events from the past
stats = mem.repair("exact")                                    # recompute the cone; equals never seeing them
memories, last_update = mem(n_id)                              # read it like TGNMemory in eval mode
```

## The Colab notebook

Nothing has to be installed by hand on Colab: the first cell adds PyG 2.8.1 to Colab's PyTorch and clones this
repository. The notebook, saved with its outputs, follows the blog post section by section: TGN in PyG, the two memory
evaluation protocols, exact repair and the step index, the leak for interactions and for users, plain versus bit-exact
versus block-invariant repair, repeated requests, the DyGFormer baseline, late events, the contractive cell and
explanations, and finally every figure of the post, redrawn from `results/`. Four parts of the pipeline are written out
in the notebook itself and checked against the package: the data preprocessing (PyG's `JODIEDataset`, split by time), the
model (`TGNMemory`, a `TransformerConv` embedding and an MLP decoder), one training epoch and the test loop. Section 13
reruns four results at full settings and, on Colab, only runs when `FULL_RUN = True`.
`notebooks/make_notebook_final.py` generates the notebook; with `--bake` it also runs every cell and stores the outputs.

## Results and how the numbers are checked

Each run wrote one JSON file to `results/`. None of the post's numbers is typed by hand: `scripts/make_numbers_final.py`
and `scripts/make_numbers_final2.py` compute them into `report/numbers.json` and `report/numbers2.json`, and
`scripts/verify_final2.py` recomputes each one independently from the per-run files and the raw data (running
`scripts/verify_final.py` as well). The figures come from `scripts/make_figures_final.py` and
`scripts/make_figures_final2.py`. `report/blog_figures/` holds the blog post's figures as images: the result plots from
these two scripts, plus the post's diagrams, its tables and its animation.

```bash
python scripts/make_numbers_final.py && python scripts/make_numbers_final2.py
python scripts/verify_final2.py            # exit status 1 if a number differs (raw-data numbers need prepare_data.py)
python scripts/make_figures_final.py && python scripts/make_figures_final2.py
```

## Rerunning the experiments

Big files go to `$LATEGRAPH_HOME` (`~/.cache/lategraph` by default): about 5 GB of data and, after training, 4.1 GB of
checkpoints. Every run behind the results is listed in a job file under `scripts/jobs/`: `final_*.txt` and
`final2_*.txt` for the blog post, `ext_*.txt` for the extended experiments. `jobrunner.py` runs N jobs of a list at a
time and lets a job wait until the checkpoints it needs exist, so several lists can be started at once; everything
together takes about a day of CPU time on a laptop.

```bash
python scripts/prepare_data.py                                                       # download the data (one time)
python scripts/jobs/jobrunner.py scripts/jobs/final_train_jobs.txt 5 train          # TGN seeds 3 and 4, and LastFM
python scripts/jobs/jobrunner.py scripts/jobs/final_train2_jobs.txt 2 train2        # JODIE, contractive TGN, lambda ablation
python scripts/jobs/jobrunner.py scripts/jobs/final_dyrep_jobs.txt 2 dyrep          # DyRep: training and experiments
python scripts/jobs/jobrunner.py scripts/jobs/final_exp_jobs.txt 6 exp              # exactness, streaming, deletion, LiRA, more
python scripts/jobs/jobrunner.py scripts/jobs/final_trdel_jobs.txt 2 trdel          # deletions inside the training period
python scripts/jobs/jobrunner.py scripts/jobs/final_trdel_recent_jobs.txt 1 recent
python scripts/jobs/jobrunner.py scripts/jobs/final_crnn_c_jobs.txt 1 crnn_c         # contractive cell: row-bound ablation
python scripts/jobs/jobrunner.py scripts/jobs/final_review_jobs.txt 1 review        # tgbl-review; then final_review_exp_jobs.txt
python scripts/jobs/jobrunner.py scripts/jobs/final_review2_jobs.txt 3 review2      # tgbl-review seeds 1 and 2, learned restart
python scripts/jobs/jobrunner.py scripts/jobs/final_lira_know_jobs.txt 6 know       # weaker attackers that know some events
python scripts/jobs/jobrunner.py scripts/jobs/final_lira_after_jobs.txt 5 after     # attacks later than the request; fewer pairs
python scripts/jobs/jobrunner.py scripts/jobs/final_ep30_jobs.txt 2 ep30            # 30-epoch models: is the leak different?
python scripts/jobs/jobrunner.py scripts/jobs/final2_users_jobs.txt 3 users         # deleting users (plus --block 64 runs)
python scripts/jobs/jobrunner.py scripts/jobs/final2_repeated_jobs.txt 3 repeated   # eight requests in a row
python scripts/jobs/jobrunner.py scripts/jobs/final2_blockinv_jobs.txt 1 blockinv   # block invariance, four datasets
python scripts/jobs/jobrunner.py scripts/jobs/final2_lira_block_jobs.txt 1 lirablock # interaction attack, block-invariant
python scripts/jobs/jobrunner.py scripts/jobs/final2_dygformer_jobs.txt 2 dygformer # DyGFormer baseline, extra seeds
python scripts/jobs/jobrunner.py scripts/jobs/final2_bench_user_jobs.txt 1 benchuser # timing the deletion of one user
python scripts/scale_blockinv.py --data tgbl-coin --threads 4                        # block invariance on tgbl-coin
bash scripts/pyg_fixes/eval_with_fixes.sh tgn_wikipedia_s0 ...                       # test AP once PyG's two bugs are fixed
python scripts/bench_repair.py --data wikipedia reddit mooc lastfm tgbl-review       # timings (use an idle machine)
python scripts/bench_age.py --data wikipedia reddit mooc lastfm                      # repair time by the age of the edit
python scripts/analyze_influence.py                                                  # attention versus each influence channel
python scripts/final_facts.py                                                        # facts about the data and protocols
python scripts/aggregate.py && python scripts/make_tables_final.py --data            # results/summary.json, LaTeX tables
```

For the MKL runs of the block-invariance experiment you need an x86-64 build of PyTorch (see
`scripts/jobs/final2_blockinv_mkl_jobs.txt`). The lists `final_rest*_jobs.txt` and `final_review3/4*_jobs.txt` rerun
parts of other lists that were interrupted.

## Settings

| environment variable | default | effect |
|---|---|---|
| `LATEGRAPH_HOME` | `~/.cache/lategraph` | folder for data and checkpoints |
| `LATEGRAPH_CODE` | `/content/CS224_Final_Project_LateGraph` | path of this repository for the notebook (set it to run the notebook locally) |
| `LATEGRAPH_BLOG_DIR` | not set | if set, the blog post's numbers and figures are also written there, and its template is checked |
| `LATEGRAPH_PAPER_DIR` | not set | if set, LaTeX numbers, tables and figures for a paper are also written there |
| `LATEGRAPH_FRESH_CHECK` | not set | a JSON record of a run in a fresh environment, quoted in the notebook's summary when it is baked |

Without these variables, the scripts read and write only inside the repository, so a fresh clone behaves exactly like our
copy.

## Layout

```
lategraph/   the package: data.py (streams, splits, step grid for JODIE, TGB, SEC), delays.py, model.py (TGN, JODIE,
             contractive cells), train.py, memory.py (RetroactiveTGNMemory), blockinv.py (BlockInvariantTGNMemory),
             dyrep.py (DyRep), dygformer.py, neighbors.py, stream.py (policies and evaluation), certify.py, restarter.py,
             sec.py (SEC Form 4), notebook_helpers.py (code shared by the notebook), stats.py, paths.py
scripts/     data download, training and experiment scripts, make_numbers/figures/tables, verify_final*, jobs/, pyg_fixes/
tests/       unit tests on synthetic data: our kernel against PyG, exact repair against recomputation (float32, float64,
             ties), indexed repair against the full walk (bit for bit), block invariance, the other memory models, DyRep,
             the contractive cell and its bounds
notebooks/   LateGraph_final.ipynb (Colab notebook with saved outputs), make_notebook_final.py, bake_outputs.py
results/     one JSON file per run, plus summary.json
report/      generated numbers (numbers.json, numbers2.json), LaTeX tables and figures, and the blog post's figures as
             images (blog_figures/)
```

## Data and licences

The repository contains no data; `scripts/prepare_data.py` downloads everything.

* JODIE Wikipedia, Reddit, MOOC and LastFM (Kumar et al., KDD 2019), loaded through
  `torch_geometric.datasets.JODIEDataset`.
* tgbl-review and tgbl-coin (Huang et al., NeurIPS 2023, TGB), from the Hugging Face mirror `stanford-star/tgb` at
  revision `af2aaea1b75bf58dcc9d01521d0347c89afec878`; the tgbl-coin download is verified against the SHA-256 stored in
  `results/scale/data_tgbl-coin.json`. The mirror states a licence for each dataset (tgbl-coin: CC BY-NC; tgbl-review:
  academic research only).
* SEC Form 4 in its point-in-time version, from `ZipLime/insider-trading` on Hugging Face (Apache-2.0; source: SEC
  EDGAR) at revision `dd96ce005c3e82438a6017ba157357641b80e159`, knowledge years 2023-2026.

## License

MIT, see [LICENSE](LICENSE). The two patches in `scripts/pyg_fixes/` change PyG, which is MIT-licensed too. For citing
this work, see [CITATION.cff](CITATION.cff).
