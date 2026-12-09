import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv, GraphConv, MessagePassing, global_add_pool, global_max_pool, global_mean_pool,
)


class SignedEdgeConv(MessagePassing):
    """Aggregate positive and negative neighbors through distinct learned transforms."""

    def __init__(self, in_channels, out_channels):
        super().__init__(aggr="add")
        self.neighbors = nn.Linear(2 * in_channels, out_channels, bias=False)
        self.root = nn.Linear(in_channels, out_channels)

    def forward(self, x, edge_index, edge_weight=None):
        if edge_weight is None:
            edge_weight = x.new_ones(edge_index.size(1))
        neighbors = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        return self.neighbors(neighbors) + self.root(x)

    def message(self, x_j, edge_weight):
        weight = edge_weight.unsqueeze(1)
        return torch.cat((x_j * weight.clamp_min(0), x_j * (-weight).clamp_min(0)), dim=1)


class BrainGNN(nn.Module):
    """Configurable GNN for fixed-atlas brain graphs.

    feat:    'corrz' = (standardised) correlation profile as node features;
             'id'    = learnable ROI embedding only -> all subject info lives in the edges.
    readout: 'mean', 'mean_max', or 'flatten' (keeps ROI identity).
    conv:    'gcn' (needs nonnegative weights), 'graph', or 'edge_aware' (both signed).
    """

    def __init__(self, feat="corrz", readout="flatten", conv="gcn", hidden=64,
                 dropout=0.5, n_roi=116, out_ch=8, depth=2):
        super().__init__()
        if depth < 2:
            raise ValueError("BrainGNN depth must be at least two")
        self.feat, self.readout, self.R, self.out_ch, self.dropout = feat, readout, n_roi, out_ch, dropout
        in_dim = n_roi
        if feat == "id":
            self.emb = nn.Embedding(n_roi, hidden)
            in_dim = hidden
        Conv = {"gcn": GCNConv, "graph": GraphConv, "edge_aware": SignedEdgeConv}[conv]
        self.c1, self.c2 = Conv(in_dim, hidden), Conv(hidden, hidden)
        self.bn1, self.bn2 = nn.BatchNorm1d(hidden), nn.BatchNorm1d(hidden)
        self.extra_convs = nn.ModuleList(Conv(hidden, hidden) for _ in range(depth - 2))
        self.extra_norms = nn.ModuleList(nn.BatchNorm1d(hidden) for _ in range(depth - 2))
        if readout == "mean":
            self.head = nn.Linear(hidden, 1)
        elif readout == "mean_max":
            self.head = nn.Linear(2 * hidden, 1)
        else:
            self.proj = nn.Linear(hidden, out_ch)
            self.head = nn.Linear(n_roi * out_ch, 1)

    def forward(self, x, edge_index, batch=None, edge_weight=None, edge_z=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = x
        if self.feat == "id":
            h = self.emb(torch.arange(x.size(0), device=x.device) % self.R)
        h = F.relu(self.bn1(self.c1(h, edge_index, edge_weight)))
        for conv, norm in zip((self.c2, *self.extra_convs), (self.bn2, *self.extra_norms)):
            h = F.dropout(h, self.dropout, self.training)
            h = F.relu(norm(conv(h, edge_index, edge_weight)))
        if self.readout == "mean":
            g = global_mean_pool(h, batch)
        elif self.readout == "mean_max":
            g = torch.cat((global_mean_pool(h, batch), global_max_pool(h, batch)), dim=1)
        else:  # graphs are batched consecutively with exactly R nodes each
            g = F.relu(self.proj(h)).reshape(-1, self.R * self.out_ch)
        g = F.dropout(g, self.dropout, self.training)
        return self.head(g)


class EdgeLinear(MessagePassing):
    """Linear model over the graph's edges: sum_e W[roi_u, roi_v] * z_e (W symmetric).

    Written as message passing so GNNExplainer's edge mask also gates this path;
    removing an edge removes its contribution.
    """

    def __init__(self, n_roi=116):
        super().__init__(aggr="add")
        self.R = n_roi
        self.W = nn.Parameter(torch.zeros(n_roi, n_roi))

    def forward(self, edge_index, edge_z, n_nodes, batch):
        roi = torch.arange(n_nodes, device=edge_index.device) % self.R
        out = self.propagate(edge_index, z=edge_z.view(-1, 1), ri=roi.view(-1, 1), size=(n_nodes, n_nodes))
        return global_add_pool(out, batch)  # [B, 1]

    def message(self, z, ri_i, ri_j):
        Ws = 0.5 * (self.W + self.W.t())
        return z * Ws[ri_j.view(-1), ri_i.view(-1)].view(-1, 1)


class HybridGNN(nn.Module):
    """logit = bias + EdgeLinear(graph edges) [+ edge-only GNN]."""

    def __init__(self, use_gnn=True, n_roi=116, **gnn_kw):
        super().__init__()
        self.lin = EdgeLinear(n_roi)
        self.bias = nn.Parameter(torch.zeros(1))
        self.gnn = BrainGNN(n_roi=n_roi, **gnn_kw) if use_gnn else None

    def forward(self, x, edge_index, batch=None, edge_weight=None, edge_z=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        out = self.lin(edge_index, edge_z, x.size(0), batch) + self.bias
        if self.gnn is not None:
            out = out + self.gnn(x, edge_index, batch, edge_weight)
        return out
