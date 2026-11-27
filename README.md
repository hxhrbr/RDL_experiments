# RDL Experiments

This repository contains experimental extensions of Relational Deep Learning (RDL) [1], evaluated on the RelBench benchmark [2]. It provides three modules.

**tables_to_edges** constructs the relational graph so that link tables, meaning tables with exactly two foreign keys, are represented as typed edges carrying their own features instead of as nodes. It includes encoders for node and edge features, relative-time encodings for nodes and edges, and a heterogeneous graph attention network that uses edge features. Optionally, each edge receives an effective timestamp, defined as the latest timestamp among the edge and its endpoints, so that temporal neighbour sampling does not access future information.

**temporal_chunks** partitions the edges of a sampled subgraph into consecutive time periods, according to the latest timestamp of their endpoints, and performs message passing period by period in chronological order. Edges without a timestamp are included in every period.

**parallel_chunks** uses the same partition but processes all periods in a single forward pass by batching the per-period subgraphs as a disjoint union. It returns one embedding per entity and period, which can be passed to a sequence model.

## Installation

```bash
git clone https://github.com/hxhrbr/RDL_experiments.git
cd RDL_experiments
pip install -r requirements.txt
```

PyTorch Geometric may require wheels that match the installed PyTorch and CUDA versions; see its installation guide.

## Usage

The repository root must be on the Python path. Datasets and tasks are loaded through RelBench.

### Graph with link tables as edges

```python
from relbench.datasets import get_dataset
from relbench.modeling.utils import get_stype_proposal
from tables_to_edges.modeling.graph import make_pkey_fkey_graph

db = get_dataset("rel-f1", download=True).get_db()
col_to_stype_dict = get_stype_proposal(db)

data, node_col_stats, edge_col_stats = make_pkey_fkey_graph(
    db,
    col_to_stype_dict=col_to_stype_dict,
    edge_tables={"<link_table>"},  # tables with exactly two foreign keys
    cache_dir="cache/rel-f1",
    add_effective_time=True,
)
```

If the database contains text columns, pass `text_embedder_cfg` as in the RelBench examples. The returned graph is used with `HeteroEncoder`, `HeteroTemporalEncoder` and `HeteroGAT` from `tables_to_edges.modeling.nn`.

### Temporal models

Both temporal models operate on mini-batches produced by the standard RDL pipeline.

```python
from relbench.tasks import get_task
from relbench.modeling.graph import make_pkey_fkey_graph, get_node_train_table_input
from torch_geometric.loader import NeighborLoader
from temporal_chunks.temporal_chunks_model import Model

task = get_task("rel-f1", "driver-dnf", download=True)
data, col_stats_dict = make_pkey_fkey_graph(db, col_to_stype_dict=col_to_stype_dict)

table_input = get_node_train_table_input(table=task.get_table("train"), task=task)
loader = NeighborLoader(
    data,
    num_neighbors=[128, 64],
    time_attr="time",
    input_nodes=table_input.nodes,
    input_time=table_input.time,
    transform=table_input.transform,
    batch_size=512,
)

model = Model(data, col_stats_dict, num_layers=2, channels=128,
              out_channels=1, aggr="sum", norm="batch_norm")

for batch in loader:
    pred = model(min_timestamp, max_timestamp, update_period,
                 batch, task.entity_table)
```

`min_timestamp` and `max_timestamp` must bound every timestamp in the sampled subgraphs and `update_period` sets the period length, all in Unix seconds.

The model in `parallel_chunks.parallel_chunks_model` has the same interface without `out_channels` and `norm`. It returns a tensor of shape `[num_seeds, channels, num_periods]`, and the optional argument `max_parts_in_parallel` limits how many periods are processed at once.

### Notebooks

| Notebook | Description |
|---|---|
| [temporal_chunks_WBtesting.ipynb](https://colab.research.google.com/drive/1phyYCYzlIKnllYvH8LftxRMXNo5a9pPu?usp=sharing) | Training of `temporal_chunks` with a hyperparameter sweep |
| [parallel_chunks_1.ipynb](https://colab.research.google.com/drive/1n2wpBYTCEGXw-UA8X-BaDsy6XGNYlARz?usp=sharing) | Example usage of `parallel_chunks` |

## References

[1] M. Fey et al. Relational Deep Learning: Graph Representation Learning on Relational Databases. arXiv:2312.04615, 2023.

[2] J. Robinson et al. RelBench: A Benchmark for Deep Learning on Relational Databases. arXiv:2407.20060, 2024.

Parts of the encoder and graph construction code are adapted from RelBench.
