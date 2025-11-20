from copy import deepcopy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter
from encoder import MixEncoder
from utils import compute_feature_similarity, robust_clique_expansion, dropout_feature


class SCOPE(nn.Module):
    def __init__(self, in_feats, out_feats, hid_dim=256, n_layers=2,
                 lam_smooth=1.0, thrd_homo=0.05,
                 lam_kd=1.0, tau=0.4,
                 k_sp=5,
                 aug_feat_rate=0,
                 dropout=0,
                 data=None,
                 **kwargs):
        super().__init__()
        self.name = 'SCOPE'

        self.encoder = MixEncoder(in_feats, hid_dim, hid_dim=hid_dim, n_layers=n_layers - 1, dropout=dropout)
        self.classifier = nn.Linear(hid_dim, out_feats)

        self.lam_smooth = lam_smooth
        self.thrd_homo = thrd_homo
        self.lam_kd = lam_kd
        self.tau = tau
        self.aug_feat_rate = aug_feat_rate

        self.scale_hyperedge = data.M >= 1e4
        self.k_sp = k_sp

    def reset_parameters(self):
        self.encoder.reset_parameters()
        self.classifier.reset_parameters()

    def forward(self, data):
        x = self.encoder(data.x)
        return self.classify(x)

    def encode(self, x):
        return self.encoder(x)

    def classify(self, x):
        return self.classifier(x)

    def fit(self, data, train_mask, val_mask, test_mask, args, verbose=False, reset_params=True, **kwargs):
        with torch.no_grad():
            homo_data = self.preprocess_homo_data(data)

        if reset_params:
            self.reset_parameters()
        optimizer = torch.optim.Adam([
            {'params': self.encoder.parameters()},
            {'params': self.classifier.parameters()},
        ], lr=args.lr, weight_decay=args.weight_decay)

        best_acc = 0
        best_weight = None
        patience = 30
        bad_cnt = 0
        for epoch in range(args.n_epochs):
            self.train()
            x_aug = dropout_feature(data.x, p=self.aug_feat_rate)
            h = self.encode(data.x)
            out = self.classify(h)
            hyper_h = self.encoder(x_aug, data.edge_index)
            optimizer.zero_grad()
            loss = self.training_loss_fn(h, out, hyper_h, data.y, train_mask, homo_data, data)
            loss.backward()
            optimizer.step()

            # Validation
            eval_dict = self.evaluate(data, val_mask)
            loss_val, acc_val = eval_dict['loss'], eval_dict['acc']

            if verbose and (epoch + 1) % 50 == 0:
                print(f"Epoch: {epoch+1:04d} loss_train= {loss:.5f}",
                      f"loss_val= {loss_val:.5f} acc_val= {acc_val:.5f}")

            if acc_val >= best_acc:
                bad_cnt = 0
                if acc_val > best_acc:
                    best_acc = acc_val
                    best_weight = deepcopy(self.state_dict())
            else:
                bad_cnt += 1
                if bad_cnt >= patience:
                    break

        self.load_state_dict(best_weight)

    def training_loss_fn(self, homo_h, out, hyper_h, y, train_mask, homo_data, hyper_data):
        edge_index, edge_weight = homo_data['edge_index'], homo_data['edge_weight']
        hyperedge_index = hyper_data.edge_index

        loss = F.cross_entropy(out[train_mask], y[train_mask])

        n_hyperedges = int(hyperedge_index[1].max() + 1)
        hyper_he = scatter(hyper_h[hyperedge_index[0]], hyperedge_index[1], dim=0, dim_size=n_hyperedges, reduce='mean')
        homo_he = scatter(homo_h[hyperedge_index[0]], hyperedge_index[1], dim=0, dim_size=n_hyperedges, reduce='mean')
        if not self.scale_hyperedge:
            loss_kd = self.dual_view_contrastive_loss(homo_he, hyper_he)
        else:
            loss_kd = self.dual_view_contrastive_loss(homo_he, hyper_he, batch_size=512)

        loss_smooth = torch.mean(torch.norm(out[edge_index[0]] - out[edge_index[1]], p=2, dim=1) * edge_weight)

        loss += self.lam_kd * loss_kd + self.lam_smooth * loss_smooth
        return loss

    def sim(self, z1, z2):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def semi_loss(self, z1, z2):
        def f(x): return torch.exp(x / self.tau)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))
        return -torch.log(between_sim.diag() / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))

    def random_batched_semi_loss(self, z1, z2, batch_size):
        n_nodes = z1.size(0)
        def f(x): return torch.exp(x / self.tau)
        batch_inds = torch.randperm(n_nodes)[: batch_size].to(z1.device)
        refl_sim = f(self.sim(z1[batch_inds], z1))      # (B, N)
        between_sim = f(self.sim(z1[batch_inds], z2))   # (B, N)
        return -torch.log(
            between_sim[:, batch_inds].diag()
            / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim[:, batch_inds].diag()))

    def dual_view_contrastive_loss(self, x1, x2, reduction='mean', batch_size=0):
        if batch_size == 0:
            l1 = self.semi_loss(x1, x2)
            l2 = self.semi_loss(x2, x1)
        else:
            l1 = self.random_batched_semi_loss(x1, x2, batch_size)
            l2 = self.random_batched_semi_loss(x2, x1, batch_size)
        loss = (l1 + l2) / 2
        if reduction == 'mean':
            return torch.mean(loss)
        else:
            return loss

    def preprocess_homo_data(self, data):
        n_nodes = data.x.shape[0]
        n_hyperedges = int(data.edge_index[1].max() + 1)
        adj_t = robust_clique_expansion(data.x, data.edge_index, n_nodes=n_nodes, n_edges=n_hyperedges,
                                        alpha_v=-0.5, alpha_e=-1, k=self.k_sp, thrd_sim=self.thrd_homo)
        row, col, edge_weight = adj_t.coo()
        edge_index = torch.stack((row, col), dim=0)

        mask_drop = compute_feature_similarity(edge_index, data.x) < self.thrd_homo
        edge_index = edge_index[:, ~mask_drop]
        edge_weight = edge_weight[~mask_drop]
        return {
            'edge_index': edge_index,
            'edge_weight': edge_weight,
        }

    @torch.no_grad()
    def evaluate(self, data, mask=None):
        self.eval()
        out = self.forward(data)
        y = data.y
        if mask is not None:
            out = out[mask]
            y = y[mask]
        return {
            'loss': F.cross_entropy(out, y),
            'acc': (out.argmax(1) == y).sum() / y.shape[0],
        }

    def __repr__(self):
        return (f"{self.name}(A={self.aug_feat_rate}, sm={self.lam_smooth}, kd=[{self.lam_kd},{self.tau}], T={self.thrd_homo})")
