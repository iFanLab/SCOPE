import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.data import Data


def load_dataset(dsname, atk_name='prbcd', atk_rate=0.05):
    dataset = {
        'cora_cc': 'cocitation_cora',
        'citeseer_cc': 'cocitation_citeseer',
        'cora_ca': 'coauthorship_cora',
        'dblp_ca': 'coauthorship_dblp',
    }.get(dsname, dsname)
    loader = np.load(open(f"data/{dataset}.npz", 'rb'), allow_pickle=True)
    loader = dict(loader)

    x = sp.csr_matrix((loader['attr_data'], loader['attr_indices'], loader['attr_indptr']), shape=loader['attr_shape'], dtype=np.float32)
    x = torch.FloatTensor(x.toarray())
    adj = sp.csr_matrix((loader['adj_data'], loader['adj_indices'], loader['adj_indptr']), shape=loader['adj_shape'], dtype=np.float32)
    hyperedge_index = torch.LongTensor(np.stack(adj.nonzero(), 0))
    y = torch.LongTensor(loader['labels'])

    # Bipartite graph (node-hyperedge)
    data = Data(
        x=x,
        edge_index=hyperedge_index,
        y=y,
        N=adj.shape[0],
        M=adj.shape[1],
    )

    loader = torch.load(f"data/{dataset}_hyper_prbcd_5.pt")
    data.train_mask = loader['train_mask']
    data.val_mask = loader['val_mask']
    data.test_mask = loader['test_mask']

    if atk_rate > 0 and atk_name is not None:
        loader = torch.load(f"data/{dataset}_hyper_{atk_name}_{int(atk_rate*100)}.pt")
        data.edge_index = loader['edge_index']
        data.train_mask = loader['train_mask']
        data.val_mask = loader['val_mask']
        data.test_mask = loader['test_mask']
        data.M = int(data.edge_index[1].max().item() + 1)

    return data
