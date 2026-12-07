import numpy as np
import torch
import random


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device in {"auto", "gpu", "cuda"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def anomaly_metrics(label: torch.Tensor, score: torch.Tensor) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score

    labels = label.detach().cpu().numpy().astype(np.int64)
    scores = score.detach().cpu().numpy()

    prediction = np.zeros_like(labels)
    prediction[np.argsort(-scores)[: int(labels.sum())]] = 1
    return {
        "AUROC": float(roc_auc_score(labels, scores)),
        "AUPRC": float(average_precision_score(labels, scores)),
        "F1-macro": float(f1_score(labels, prediction, average="macro", zero_division=0)),
        "Recall": float(recall_score(labels, prediction, zero_division=0)),
    }
