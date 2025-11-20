import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter, softmax, degree


class MixEncoder(nn.Module):
    def __init__(self, in_dim, out_dim, hid_dim=256, n_layers=1, dropout=0.5):
        super().__init__()

        self.convs = nn.ModuleList()

        if n_layers == 1:
            self.convs.append(nn.Linear(in_dim, out_dim))
        else:
            self.convs.append(nn.Linear(in_dim, hid_dim))
            for i in range(n_layers - 2):
                self.convs.append(nn.Linear(hid_dim, hid_dim))
            self.convs.append(nn.Linear(hid_dim, out_dim))

        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x, hyperedge_index=None):
        for i, conv in enumerate(self.convs):
            if hyperedge_index is not None:
                x = self.hyper_mp(conv, x, hyperedge_index)
            else:
                x = conv(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def hyper_mp(self, conv, x, hyperedge_index):
        N = x.size(0)
        E = int(hyperedge_index[1].max()) + 1
        x = torch.mm(x, conv.weight.T)

        # V2E
        d_v = degree(hyperedge_index[0], num_nodes=N)
        d_e_from_v = scatter(d_v[hyperedge_index[0]], hyperedge_index[1], dim_size=E)
        rel_norm = (d_v[hyperedge_index[0]] / d_e_from_v[hyperedge_index[1]]).unsqueeze(-1)
        x_n2e = scatter(x[hyperedge_index[0]] * rel_norm, hyperedge_index[1], dim_size=E, reduce='sum')

        with torch.no_grad():
            sims = F.cosine_similarity(x[hyperedge_index[0]], x_n2e[hyperedge_index[1]], dim=1)

        # E2V
        edge_weight = softmax(sims, hyperedge_index[0], num_nodes=N).detach()
        out = scatter(x_n2e[hyperedge_index[1]] * edge_weight.unsqueeze(-1), hyperedge_index[0], dim=0, dim_size=N, reduce='sum')

        # Add self-loops
        node_deg = degree(hyperedge_index[0], num_nodes=N) + 1
        node_deg_inv = node_deg.pow(-1).view(-1, 1)
        out = out + x * node_deg_inv

        if conv.bias is not None:
            out = out + conv.bias
        return out
