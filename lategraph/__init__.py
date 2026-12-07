"""LateGraph: keeping a temporal GNN's memory correct when events are deleted, amended or arrive late.

Modules
  data          EventStream (a timestamped interaction stream split by time), loaders for JODIE, TGB and SEC Form 4,
                and BatchGrid (how the deployed test period is cut into steps)
  delays        delay models that give every test event an arrival time (its second clock)
  model         the PyG TGN we study (TGNMemory, a TransformerConv embedding and an MLP decoder), its variants, and the
                contractive memory cells ContractiveRNNCell and ContractiveSSMCell
  train         the TGN training loop of PyG's example (train_tgn)
  memory        RetroactiveTGNMemory, a TGNMemory subclass that inserts, deletes and amends past events and repairs the
                memory exactly (the dependency cone, found with a step index), bit-exactly, or approximately (eps,
                delta, k-hop)
  blockinv      BlockInvariantTGNMemory, which pads every kernel call to a multiple of a fixed block size so that plain
                exact repair matches replay bit for bit in float32
  neighbors     TimeOrderedNeighborStore: each node's last k neighbours by occurrence time, with deletion
  stream        streaming evaluation of the late-event policies (score_pairs, Policy, evaluate_stream)
  dygformer     DyGFormer, the memory-free baseline
  dyrep         DyRep, a memory model whose update also reads the partner's neighbourhood, with its own retroactive
                memory
  restarter     a learned restart of a node's memory in the style of TIGER (one of the deletion baselines)
  certify       structural certificates for lazy deletion in noisy contractive memories
  sec           SEC Form 4 as a temporal graph with two clocks
  stats         bootstrap confidence intervals and summaries over seeds
  paths         locations of the data, the checkpoints and the results
  notebook_helpers  code shared by the cells of the Colab notebook (notebooks/LateGraph_final.ipynb)
"""
__version__ = "0.3.0"
