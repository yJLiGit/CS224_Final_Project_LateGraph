# Two bugs in PyG 2.8.1's TGN code, with fixes

We ran into both while building this project. The patches apply to PyG 2.8.1, to `torch_geometric/nn/models/tgn.py` and
`torch_geometric/utils/_scatter.py` (both part of PyG and MIT-licensed):

1. **`LastNeighborLoader.insert`.** If a node takes part in more than `size` interactions within one batch, the loader can
   keep the wrong neighbours (pyg-team/pytorch_geometric issue #10100). With `last_neighbor_loader.patch` it keeps the
   node's `size` most recent interactions.
2. **The `scatter_argmax` fallback**, used when torch-scatter is not installed. It gives empty groups the index
   `dim_size - 1` rather than `src.size(0)`, so during training `LastAggregator` can hand a node that has no messages the
   message of a different node. `scatter_argmax_fallback.patch` corrects the index.

Our models were trained with PyG as installed. Neither code path is used by the repair and deletion experiments, which
rely on `lategraph/memory.py` and `lategraph/neighbors.py`. To measure how much the bugs affect the reported accuracies,
`eval_with_fixes.sh` evaluates the test AP of trained models again with both fixes applied, under both memory protocols.
