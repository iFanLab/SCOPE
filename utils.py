import torch
import torch.nn.functional as F
from torch_sparse import SparseTensor
from torch_geometric.utils import degree


def compute_feature_similarity(edge_index: torch.Tensor, x: torch.Tensor):
    n_edges = edge_index.size(1)
    if n_edges * x.size(1) > 1e8:
        batch_size = 512
        n_batches = int((n_edges + batch_size - 1) / batch_size)
        sim = torch.empty(n_edges).to(x.device)
        for i in range(n_batches):
            batch_edge_index = edge_index[:, batch_size * i:batch_size * (i + 1)]
            sim[batch_size * i:batch_size * (i + 1)] = F.cosine_similarity(x[batch_edge_index[0]], x[batch_edge_index[1]], dim=1)
    else:
        sim = F.cosine_similarity(x[edge_index[0]], x[edge_index[1]], dim=1)
    return sim


def robust_clique_expansion(x, edge_index, edge_weight=None, n_nodes=None, n_edges=None,
                            alpha_v=-0.5, alpha_e=-1.0, k=64, thrd_sim=0):
    D_e = degree(edge_index[1], num_nodes=n_edges)
    D_e_inv = D_e.pow(alpha_e)
    D_e_inv[torch.isinf(D_e_inv)] = 0.
    D_v = degree(edge_index[0], num_nodes=n_nodes)
    D_v_inv_sqrt = D_v.pow(alpha_v)
    D_v_inv_sqrt[torch.isinf(D_v_inv_sqrt)] = 0.

    if n_nodes * n_edges < 1e8 and n_nodes * n_nodes < 1e8:
        ''' Use the dense matrix '''
        device = edge_index.device
        if edge_weight is None:
            edge_weight = torch.tensor(1.).to(device)
        H = torch.zeros((n_nodes, n_edges), dtype=edge_weight.dtype).to(device)
        H[edge_index[0], edge_index[1]] = edge_weight
        DAD = torch.mm(H * D_v_inv_sqrt.unsqueeze(-1) * D_e_inv.unsqueeze(0), H.T) * D_v_inv_sqrt.unsqueeze(0)
        DAD = SparseTensor.from_dense(DAD)
    elif n_nodes > 1e4 or n_edges > 1e4:
        ''' Use mini-batch for sparsification '''
        device = edge_index.device
        H = SparseTensor.from_edge_index(edge_index, edge_weight, sparse_sizes=(n_nodes, n_edges))
        H_transpose = SparseTensor.from_edge_index(edge_index.flip(0), edge_weight, sparse_sizes=(n_edges, n_nodes))

        # Filter out isolated nodes
        mask_nonzero = D_v != 0
        n_nonzero = int(mask_nonzero.sum())
        H_nonzero = H[mask_nonzero]
        D_v_inv_sqrt_nonzero = D_v_inv_sqrt[mask_nonzero]

        x_norm = F.normalize(x, p=2, dim=1)
        x_norm_nonzero = x_norm[mask_nonzero]

        batch_size = 512
        n_batches = (n_nodes + batch_size - 1) // batch_size
        candidate_inds = edge_index.new_empty((n_nonzero, 0))
        topk_vals = torch.empty((n_nonzero, 0)).to(device)

        for i in range(n_batches):
            idx_start = i * batch_size
            idx_end = min((i + 1) * batch_size, n_nodes)
            batch_H_transpose = H_transpose[:, idx_start:idx_end].to_dense()   # (E, b)
            batch_Dv_H_W_De = H_nonzero * D_v_inv_sqrt_nonzero.unsqueeze(-1) * D_e_inv.unsqueeze(0)
            batch_DAD = batch_Dv_H_W_De.matmul(batch_H_transpose) * D_v_inv_sqrt[idx_start:idx_end].unsqueeze(0)

            # Filter out dissimilar edges
            batch_sim = torch.mm(x_norm_nonzero, x_norm[idx_start:idx_end].T)
            batch_DAD *= (batch_sim > thrd_sim)

            prev_k = topk_vals.size(1)
            candidate_vals = torch.cat((topk_vals, batch_DAD), dim=1)
            topk_vals, topk_inds = torch.topk(candidate_vals, k=k)
            # Convert topk indices from batch to full
            mask_prev = topk_inds < prev_k
            topk_rows = torch.arange(n_nonzero).repeat_interleave(k).view(n_nonzero, -1)
            topk_inds[mask_prev] = candidate_inds[topk_rows[mask_prev], topk_inds[mask_prev]]
            topk_inds[~mask_prev] += idx_start - prev_k
            candidate_inds = topk_inds

        edge_index = torch.stack((torch.arange(n_nodes)[mask_nonzero].repeat_interleave(k).view(-1).to(device),
                                  candidate_inds.view(-1)), dim=0)
        edge_weight = topk_vals.view(-1)
        DAD = SparseTensor.from_edge_index(edge_index, edge_weight, sparse_sizes=(n_nodes, n_nodes))
    else:
        H = SparseTensor.from_edge_index(edge_index, edge_weight, sparse_sizes=(n_nodes, n_edges))
        H_transpose = SparseTensor.from_edge_index(edge_index.flip(0), edge_weight, sparse_sizes=(n_edges, n_nodes))
        # Faster than computing `A -> DAD`
        Dv_H_W_De = H.mul(D_v_inv_sqrt.view(-1, 1)).mul(D_e_inv.view(1, -1))
        DAD = Dv_H_W_De.matmul(H_transpose).mul(D_v_inv_sqrt.view(-1, 1))

    return DAD


def dropout_feature(x, p=0.5):
    drop_mask = torch.empty((x.size(1), ), dtype=torch.float32, device=x.device).uniform_(0, 1) < p
    x = x.clone()
    x[:, drop_mask] = 0
    return x
