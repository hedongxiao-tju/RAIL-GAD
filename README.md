# RAIL-GAD

Official implementation of the paper

> **RAIL-GAD: Relation-Aware Inconsistency Learning for Cross-Domain Zero-Shot Node Anomaly Detection on Multiplex Graphs**  
> Accepted to the AAAI 2027 Technical Track

## Abstract

Multiplex graphs represent real-world systems in which nodes interact through multiple types of relations. Multiplex graph anomaly detection (MGAD) aims to identify nodes that exhibit anomalous behavior within individual relations or inconsistent behavior across relations, with important applications in financial fraud detection, cybersecurity, and other risk-sensitive domains. However, existing MGAD methods typically require retraining on each target graph, limiting their generalization to unseen domains. We argue that a generalizable MGAD model should learn a transferable criterion of relational consistency, both within individual relations and across relations. Based on this insight, we propose RAIL-GAD, a Relation-Aware Inconsistency Learning framework for cross-domain zero-shot node Anomaly Detection on multiplex Graphs. RAIL-GAD employs a complementary dual-expert architecture. The relation expert captures inconsistencies across relations for each node, while the neighborhood expert captures discrepancies between nodes and their neighborhoods within each relation. Moreover, a collaborative objective encourages the experts to specialize in different anomaly patterns, and their scores are combined for direct inference on unseen graphs without target-domain adaptation. Experiments on four multiplex graphs demonstrate that RAIL-GAD consistently outperforms existing baselines in zero-shot cross-domain settings. Further analyses validate the effectiveness of its inconsistency modeling and adaptive dual-expert integration.

## Framework

| Neighborhood expert | Relation expert |
| :---: | :---: |
| [<img src="./figures/Neighbor_expert.png" alt="Neighborhood expert architecture" width="400">](./figures/Neighbor_expert.png) | [<img src="./figures/relation_expert.png" alt="Relation expert architecture" width="400">](./figures/relation_expert.png) |

## Dependencies

This release was tested with Python 3.9.23 and the following package versions.

| Package | Version |
| --- | --- |
| PyTorch | 2.4.1 (CUDA 12.4) |
| NumPy | 2.0.1 |
| SciPy | 1.13.1 |
| scikit-learn | 1.6.1 |

## Datasets

The preprocessed datasets are stored in `data/`.

Additionally, Amazon-fraud and Yelpchi-fraud datasets can be downloaded from [https://github.com/YingtongDou/CARE-GNN](https://github.com/YingtongDou/CARE-GNN) .  

| Target domain | File |
| --- | --- |
| `amazon` | `data/Amazon.mat` |
| `yelpchi` | `data/YelpChi.mat` |
| `imdb` | `data/imdb_injected.mat` |
| `freebase` | `data/freebase_injected.mat` |

Use `--data_root` to point to another directory containing these files.

## Getting Started

Run all four leave-one-domain-out folds from the repository directory.

```bash
python train.py --test_dataset all
```

Run a single fold with Freebase as the held-out target.

```bash
python train.py --test_dataset freebase
```

Each fold trains on the other three domains and evaluates on the target graph. The defaults run five trials with seeds 42–46 and train for up to 200 epochs per trial. Use `python train.py --help` for the available options.

## Reference Results

The table reports mean scores over five trials per target domain. F1-macro and recall are evaluated at a cutoff equal to the number of labeled anomalies in the target graph.

| Target domain | AUROC | AUPRC | F1-macro | Recall |
| --- | ---: | ---: | ---: | ---: |
| Amazon | 0.847375 | 0.342509 | 0.679426 | 0.402923 |
| YelpChi | 0.748315 | 0.307458 | 0.610678 | 0.334492 |
| IMDB | 0.740408 | 0.394846 | 0.691974 | 0.435500 |
| Freebase | 0.822200 | 0.483197 | 0.699871 | 0.468500 |
| Four-domain average | 0.789574 | 0.382002 | 0.670487 | 0.410354 |

## Citation

If you use this repository and find it useful, please cite our paper. Thanks! :)

```
@inproceedings{RAIL-GAD,
  title = {{RAIL-GAD}: Relation-Aware Inconsistency Learning for Cross-Domain Zero-Shot Node Anomaly Detection on Multiplex Graphs},
  author = {Liang, Chundong and Huang, Yongqi and He, Dongxiao and Li, Peiyuan and Weng, Ming and Feng, Zhiyong},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence ({AAAI-27})},
  year = {2027}
}
```