import argparse
import json
from datasets import load_dataset
from model import SCOPE


def get_args():
    parser = argparse.ArgumentParser(description='SCOPE')

    parser.add_argument('--dataset', type=str, default='cora_cc', choices=['cora_cc', 'citeseer_cc', 'cora_ca', 'dblp_ca'], help="dataset name")
    parser.add_argument('--atk_name', type=str, default='prbcd')
    parser.add_argument('--atk_rate', type=float, default=0.05)

    parser.add_argument('--hid_dim', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--lam_smooth', type=float, default=1.0)
    parser.add_argument('--thrd_homo', type=float, default=0.0)
    parser.add_argument('--lam_kd', type=float, default=1.0)
    parser.add_argument('--tau', type=float, default=0.4)
    parser.add_argument('--aug_feat_rate', type=float, default=0.0)

    parser.add_argument('--gpu', type=int, default=0)

    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--n_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=1e-3)

    args = parser.parse_args()
    config_dict = json.load(open('config.json'))
    net_kw = config_dict.get(args.dataset, {})
    parser.set_defaults(**net_kw)
    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()
    args.device = f"cuda:{args.gpu}" if args.gpu >= 0 else 'cpu'
    print(f"=== [EXP INFO]: {args.dataset} - {args.atk_name} - {args.atk_rate} ===")

    data = load_dataset(args.dataset, args.atk_name, args.atk_rate)
    n_nodes, feat_dim = data.x.shape
    n_classes = int(data.y.max().item() + 1)
    print(data)
    print(f"Train/Val/Test {int(data.train_mask.sum().item() / n_nodes * 100)}/{int(data.val_mask.sum().item() / n_nodes * 100)}/{int(data.test_mask.sum().item() / n_nodes * 100)}")

    net_kw = {
        'hid_dim': args.hid_dim,
        'n_layers': args.n_layers,
        'lam_smooth': args.lam_smooth,
        'thrd_homo': args.thrd_homo,
        'lam_kd': args.lam_kd,
        'tau': args.tau,
        'aug_feat_rate': args.aug_feat_rate,
        'dropout': args.dropout,
    }
    model = SCOPE(feat_dim, n_classes, data=data, **net_kw).to(args.device)
    data = data.to(args.device)

    model.fit(data, data.train_mask, data.val_mask, data.test_mask, args, verbose=True)
    eval_dict = model.evaluate(data, data.test_mask)

    print(f"{model} | Test loss {eval_dict['loss']:.4f} | Test acc {eval_dict['acc']:.4f}\n")
