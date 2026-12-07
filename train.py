import argparse
import warnings
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from model import RAILGAD
from data import PROJECT_ROOT, prepare_train_test_graphs
from utils import anomaly_metrics, get_device, set_seed

warnings.filterwarnings('ignore')

DATASETS = ["amazon", "yelpchi", "imdb", "freebase"]

MARGIN = 0.5
PRINT_INTERVAL = 20
EARLY_STOPPING_MIN_DELTA = 0.0
METRIC_NAMES = ["AUROC", "AUPRC", "F1-macro", "Recall"]
OR_BETA = { "amazon": 20.0, "yelpchi": 5.0, "imdb": 20.0, "freebase": 5.0}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAIL-GAD")
    parser.add_argument("--test_dataset", choices=[*DATASETS, "all"], default="all")
    parser.add_argument("--data_root", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--feature_dim", type=int, default=64)
    parser.add_argument("--attention_dim", type=int, default=32)
    parser.add_argument("--projection_dims", nargs="+", type=int, default=[128, 128, 32])
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--early_stopping_patience", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trail", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def compute_graph_loss(output: dict[str, Tensor], label: Tensor, or_beta: float) -> dict[str, Tensor]:
    relation_energy = output["relation_energy"]
    neighborhood_energy = output["neighborhood_energy"]
    label = label.reshape(-1)
    normal_mask = label == 0
    anomaly_mask = label == 1

    normal_loss = relation_energy[normal_mask].mean() + neighborhood_energy[normal_mask].mean()

    stacked_energy = torch.stack([relation_energy, neighborhood_energy], dim=-1)
    or_energy = torch.logsumexp(or_beta * stacked_energy, dim=-1) / or_beta
    anomaly_loss = F.relu(MARGIN - or_energy[anomaly_mask]).mean()

    return {
        "total": normal_loss + anomaly_loss,
        "normal": normal_loss,
        "anomaly": anomaly_loss,
    }


def train_source_domains(
    model: RAILGAD, train_graphs: list[dict], args: argparse.Namespace
) -> tuple[dict[str, Tensor], int, float, int]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    best_source_loss = float("inf")
    early_stop_reference = float("inf")
    epochs_without_improvement = 0
    trained_epochs = 0
    num_source_domains = len(train_graphs)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = {"total": 0.0, "normal": 0.0, "anomaly": 0.0}

        for graph_data in train_graphs:
            output = model(graph_data)
            losses = compute_graph_loss(output, graph_data["label"], OR_BETA[graph_data["dataset_name"]])
            (losses["total"] / num_source_domains).backward()
            for loss_name in epoch_loss:
                epoch_loss[loss_name] += float(losses[loss_name].detach()) / num_source_domains

        optimizer.step()
        trained_epochs = epoch

        if epoch_loss["total"] < best_source_loss:
            best_source_loss = epoch_loss["total"]
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

        if epoch_loss["total"] < early_stop_reference - EARLY_STOPPING_MIN_DELTA:
            early_stop_reference = epoch_loss["total"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        should_stop = (0 < args.early_stopping_patience <= epochs_without_improvement)
        if epoch == 1 or epoch % PRINT_INTERVAL == 0 or epoch == args.epochs or should_stop:
            print(
                f"Epoch {epoch:04d}/{args.epochs:04d} | "
                f"total={epoch_loss['total']:.6f} "
                f"normal={epoch_loss['normal']:.6f} "
                f"anomaly={epoch_loss['anomaly']:.6f}"
            )

        if should_stop:
            print(f"Early stopping at epoch {epoch}: no source-loss improvement for "
                  f"{epochs_without_improvement} epochs.")
            break

    return best_state, best_epoch, best_source_loss, trained_epochs


@torch.no_grad()
def evaluate_graph(model: RAILGAD, graph_data: dict) -> dict[str, float]:
    model.eval()
    output = model(graph_data)
    return anomaly_metrics(graph_data["label"], output["score"])


def summarize_metrics(metric_records: list[dict[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
    means: dict[str, float] = {}
    variances: dict[str, float] = {}
    for metric_name in METRIC_NAMES:
        values = np.asarray([record[metric_name] for record in metric_records], dtype=np.float64)
        means[metric_name] = float(values.mean())
        variances[metric_name] = float(values.var(ddof=1) if values.size > 1 else 0.0)
    return means, variances


def run_target_experiment(
    args: argparse.Namespace, target_dataset: str, device: torch.device
) -> dict[str, dict[str, float]]:
    source_datasets = [dataset for dataset in DATASETS if dataset != target_dataset]
    print(f"\nTarget: {target_dataset} | Sources: {', '.join(source_datasets)}")
    trial_metrics: list[dict[str, float]] = []

    for trial_index in range(args.trail):
        trial_seed = args.seed + trial_index
        set_seed(trial_seed)
        print(f"\n[Trail {trial_index + 1}/{args.trail}] seed={trial_seed}")

        train_graphs, test_graph = prepare_train_test_graphs(
            DATASETS, target_dataset, args.data_root, args.feature_dim, trial_seed, device
        )
        model = RAILGAD(
            input_dim=args.feature_dim,
            attention_dim=args.attention_dim,
            projection_dims=args.projection_dims,
            dropout=args.dropout,
        ).to(device)

        best_state, best_epoch, best_loss, trained_epochs = train_source_domains(model, train_graphs, args)
        model.load_state_dict(best_state)
        metrics = evaluate_graph(model, test_graph)
        trial_metrics.append(metrics)
        print(
            f"Trail result | best_epoch={best_epoch} | "
            f"trained_epochs={trained_epochs} | "
            f"best_source_loss={best_loss:.6f}"
        )
        print(" | ".join(f"{name}={metrics[name]:.6f}" for name in METRIC_NAMES))

    means, variances = summarize_metrics(trial_metrics)
    print(f"\nTarget summary: {target_dataset}")
    print(" | ".join(
        f"{name}={means[name]:.6f} (var={variances[name]:.6f})" for name in METRIC_NAMES
    ))
    return {"mean": means, "variance": variances}


def main() -> None:
    args = parse_args()
    device = get_device(args.device)

    if args.test_dataset != "all":
        run_target_experiment(args, args.test_dataset, device)
        return

    dataset_reports = {
        target_dataset: run_target_experiment(args, target_dataset, device)
        for target_dataset in DATASETS
    }

    domain_mean_records = [dataset_reports[dataset]["mean"] for dataset in DATASETS]
    overall_means, overall_variances = summarize_metrics(domain_mean_records)
    print("\nFour-domain summary")
    for dataset in DATASETS:
        means = dataset_reports[dataset]["mean"]
        variances = dataset_reports[dataset]["variance"]
        print(f"{dataset}: " + " | ".join(
            f"{name}={means[name]:.6f} (var={variances[name]:.6f})" for name in METRIC_NAMES
        ))
    print("Four-domain average: " + " | ".join(
        f"{name}={overall_means[name]:.6f} (var={overall_variances[name]:.6f})" for name in METRIC_NAMES
    ))


if __name__ == "__main__":
    main()
