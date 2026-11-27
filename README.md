# Temporal and edge-aware GNNs for Relational Deep Learning

Experiments extending **Relational Deep Learning (RDL)** — which turns a relational database into a heterogeneous temporal graph and trains graph neural networks on it — with two ideas:

1. **Treating link tables as edges with features**, instead of as nodes.
2. **Running message passing in chronological order**, by partitioning a sampled subgraph's edges into time periods.

Built on the RDL framework ([paper](https://arxiv.org/abs/2312.04615)) and evaluated on the **RelBench** benchmark ([paper](https://arxiv.org/abs/2407.20060)). Developed as a university project at ETH Zürich.

---

## 1. `tables_to_edges` — link tables as edges

In standard RDL every table becomes a node type and every primary–foreign key link becomes an edge. But many tables exist only to connect two others (e.g. a `results` table linking `drivers` and `races`). Modelling those rows as *nodes* adds an extra hop and hides the fact that they describe a relationship.

This module builds the graph differently:

- **`make_pkey_fkey_graph(..., edge_tables=...)`** — tables listed in `edge_tables` (each with exactly two foreign keys) become **typed edges** that carry their own feature columns, materialised as PyTorch Frame tensor frames. Reverse edges are added so messages flow both ways.
- **`effective_time`** — optionally assigns each edge the latest timestamp among the edge and its endpoints. This works around PyG `NeighborLoader`'s lack of temporal filtering when both nodes and edges carry timestamps, so sampling never leaks future information.
- **`HeteroEncoder`** — encodes node *and* edge features with per-type PyTorch Frame models.
- **`HeteroTemporalEncoder`** — relative-time encodings (seed time minus event time) for nodes and edges.
- **`HeteroGAT`** — heterogeneous graph attention that uses the encoded edge features as attention inputs (`GATConv` with `edge_dim`).

## 2. `temporal_chunks` — message passing in temporal order

Standard RDL passes messages over all edges of the sampled subgraph at once. Here, each edge gets an **introduction time** (the latest timestamp of its endpoints), and edges are partitioned into consecutive periods of fixed length (`partition_edges_by_time_dict`). Edges without any timestamp are included in every period.

The GNN then processes the periods **sequentially**: at each step it runs only on the nodes touched by that period's edges and adds the result back into the node states. Information therefore propagates in the order events actually happened. `forward_dst_readout` provides an ID-aware variant for link-level readouts.

## 3. `parallel_chunks` — all periods in parallel

The same time partitioning, but all periods are processed **at once**: each period's subgraph is built (`make_subgraph_for_part`), the subgraphs are packed into one disjoint batch with PyG `Batch`, and a single GNN pass covers them all. `max_parts_in_parallel` caps memory use.

The output is a **sequence of embeddings per entity**, shaped `[seeds, channels, periods]` — one representation per time period, ready for a downstream sequence model. `utils.py` contains helpers for building labels for the RelBench `rel-f1` driver tasks.

---

## Experiments

Experiments were run on RelBench tasks and tracked with Weights & Biases, including hyperparameter sweeps on A100 GPUs.

## Repository structure

```
tables_to_edges/
    modeling/graph.py    # graph construction with link tables as edges
    modeling/nn.py       # node+edge encoders, temporal encoder, HeteroGAT
temporal_chunks/
    temporal_chunks_model.py   # sequential per-period message passing
parallel_chunks/
    parallel_chunks_model.py   # batched per-period message passing
    utils.py                   # rel-f1 label helpers
```

## Usage

| Notebook | Try on Colab | Description |
|----------|--------------|-------------|
| temporal_chunks_WBtesting.ipynb | [<img align="center" src="https://colab.research.google.com/assets/colab-badge.svg" />](https://colab.research.google.com/drive/1phyYCYzlIKnllYvH8LftxRMXNo5a9pPu?usp=sharing) | `temporal_chunks` with a W&B hyperparameter sweep |
| parallel_chunks_1.ipynb | [<img align="center" src="https://colab.research.google.com/assets/colab-badge.svg" />](https://colab.research.google.com/drive/1n2wpBYTCEGXw-UA8X-BaDsy6XGNYlARz?usp=sharing) | Example usage of `parallel_chunks` |

To run locally:

```bash
pip install -r requirements.txt
```

## Acknowledgements

Builds on [RelBench](https://github.com/snap-stanford/relbench) and the RDL reference models. Several modules (`HeteroEncoder`, `HeteroTemporalEncoder`, graph construction) are adapted from RelBench's `relbench.modeling` and extended to support edge features and temporal partitioning.
