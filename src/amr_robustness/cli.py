"""Command line interface for RadioML AMR robustness experiments."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from amr_robustness.attacks import compute_spr_db, fgsm_attack, pgd_attack
from amr_robustness.config import (
    create_run_dirs,
    find_latest_run,
    load_config,
    normalize_config,
    save_config,
)
from amr_robustness.data import (
    IQDataset,
    dataset_statistics,
    format_dataset_statistics,
    generate_synthetic_iq_dataset,
    load_radioml2016a,
    split_dataset,
)
from amr_robustness.defenses import fgsm_adversarial_training_loss, predict_with_smoothing
from amr_robustness.metrics import (
    accuracy_by_snr,
    attack_success_rate,
    communication_summary,
    compute_evm,
    confusion_matrix,
    overall_accuracy,
    per_class_accuracy,
    robust_accuracy_by_snr,
)
from amr_robustness.models import create_model
from amr_robustness.training import evaluate_model, fit, resolve_device
from amr_robustness.utils import load_checkpoint, save_checkpoint, seed_everything
from amr_robustness.visualization.report_figures import generate_report_figures


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amr-robustness", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    data_info = subparsers.add_parser("data-info", help="Inspect a RadioML pickle dataset.")
    data_info.add_argument("--dataset-path", required=True)
    data_info.add_argument("--subset", type=int, default=None)
    data_info.set_defaults(func=cmd_data_info)

    train = subparsers.add_parser("train", help="Train an AMR classifier.")
    train.add_argument("--config", default="configs/smoke.yaml")
    train.add_argument("--dataset-path", default=None)
    train.add_argument("--synthetic", action="store_true")
    train.add_argument("--model", choices=["cnn", "resnet"], default=None)
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--subset", type=int, default=None)
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--adv-train", choices=["fgsm"], default=None)
    train.add_argument("--adv-spr-db", type=float, default=None)
    train.add_argument("--adv-weight", type=float, default=1.0)
    train.add_argument("--device", default="auto")
    train.set_defaults(func=cmd_train)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate a checkpoint on clean data.")
    add_checkpoint_args(evaluate)
    evaluate.add_argument("--dataset-path", default=None)
    evaluate.add_argument("--synthetic", action="store_true")
    evaluate.add_argument("--batch-size", type=int, default=None)
    evaluate.add_argument("--device", default="auto")
    evaluate.set_defaults(func=cmd_evaluate)

    attack = subparsers.add_parser("attack", help="Evaluate FGSM/PGD robustness.")
    add_checkpoint_args(attack)
    attack.add_argument("--dataset-path", default=None)
    attack.add_argument("--synthetic", action="store_true")
    attack.add_argument("--attack", choices=["fgsm", "pgd"], default="fgsm")
    attack.add_argument("--spr-db", type=float, default=10.0)
    attack.add_argument("--epsilon", type=float, default=None)
    attack.add_argument("--pgd-steps", type=int, default=5)
    attack.add_argument("--step-size", type=float, default=None)
    attack.add_argument("--batch-size", type=int, default=None)
    attack.add_argument("--device", default="auto")
    attack.set_defaults(func=cmd_attack)

    figures = subparsers.add_parser("make-figures", help="Generate paper figures from a run dir.")
    figures.add_argument("--run-dir", default=None)
    figures.add_argument("--latest", action="store_true")
    figures.add_argument("--output-dir", default="outputs")
    figures.add_argument("--save-pdf", action="store_true")
    figures.set_defaults(func=cmd_make_figures)
    return parser


def add_checkpoint_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--output-dir", default="outputs")


def cmd_data_info(args: argparse.Namespace) -> None:
    dataset = load_radioml2016a(args.dataset_path, subset=args.subset)
    print(format_dataset_statistics(dataset_statistics(dataset)))


def cmd_train(args: argparse.Namespace) -> None:
    config = normalize_config(load_config(args.config))
    overrides = {
        "synthetic": True if args.synthetic else None,
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "subset": args.subset,
        "seed": args.seed,
    }
    config.update({key: value for key, value in overrides.items() if value is not None})
    seed_everything(int(config["seed"]))

    dataset = load_experiment_dataset(config, dataset_path=args.dataset_path)
    splits = split_dataset_from_config(dataset, config)
    batch_size = int(config["batch_size"])
    loaders = make_loaders(splits, batch_size=batch_size, seed=int(config["seed"]))

    run_paths = create_run_dirs(config["output_dir"])
    save_config(config, run_paths.run_dir / "config_resolved.yaml")

    model_name = str(config["model"])
    model = create_model(
        model_name,
        num_classes=dataset.num_classes,
        sample_length=dataset.sample_length,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))

    metadata = {"dataset": dataset.source, "synthetic": bool(config.get("synthetic", False))}
    if args.adv_train == "fgsm":
        train_result = fit_fgsm_adversarial(
            model,
            loaders["train"],
            loaders["val"],
            optimizer=optimizer,
            criterion=criterion,
            epochs=int(config["epochs"]),
            device=args.device,
            output_dir=run_paths.run_dir,
            model_name=model_name,
            class_names=list(dataset.label_names),
            config=config,
            metadata=metadata,
            adv_spr_db=float(args.adv_spr_db or 15.0),
            adv_weight=float(args.adv_weight),
        )
        defenses_completed = ["fgsm_adv_training"]
    else:
        train_result = fit(
            model,
            loaders["train"],
            loaders["val"],
            optimizer=optimizer,
            criterion=criterion,
            epochs=int(config["epochs"]),
            device=args.device,
            output_dir=run_paths.run_dir,
            run_name=model_name,
            model_name=model_name,
            class_names=list(dataset.label_names),
            config=config,
            metadata=metadata,
        )
        normalize_checkpoint_names(run_paths.run_dir, model_name)
        defenses_completed = []

    checkpoint = run_paths.checkpoints_dir / "best_model.pt"
    load_checkpoint(checkpoint, model=model, map_location="cpu")
    clean = evaluate_dataset(model, loaders["test"], criterion=criterion, device=args.device)
    write_clean_outputs(run_paths.run_dir, clean, dataset.label_names)

    defense_rows = evaluate_configured_defenses(model, loaders["test"], config, args.device)
    if defense_rows:
        pd.DataFrame(defense_rows).to_csv(run_paths.metrics_dir / "defense_metrics.csv", index=False)
        defenses_completed.extend(sorted({str(row["defense"]) for row in defense_rows}))

    summary = {
        "run_id": run_paths.run_dir.name,
        "model": model_name,
        "dataset": dataset.source,
        "synthetic": bool(config.get("synthetic", False)),
        "seed": int(config["seed"]),
        "best_val_accuracy": float(train_result["best_metric"]),
        "test_accuracy": float(clean["accuracy"]),
        "attacks_completed": [],
        "defenses_completed": defenses_completed,
        "figures": [],
    }
    write_json(run_paths.run_dir / "summary.json", summary)
    manifest = generate_report_figures(run_paths.run_dir, save_pdf=bool(config.get("figures", {}).get("save_pdf", False)))
    update_summary(run_paths.run_dir, figures=manifest["generated"])
    print(f"run_dir: {run_paths.run_dir}")
    print(f"test_accuracy: {clean['accuracy']:.4f}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    checkpoint_path = resolve_checkpoint(args)
    model, config, class_names = load_model_from_checkpoint(checkpoint_path, device=args.device)
    dataset = load_experiment_dataset(config, dataset_path=args.dataset_path, force_synthetic=args.synthetic)
    splits = split_dataset_from_config(dataset, config)
    loaders = make_loaders(splits, batch_size=args.batch_size or int(config["batch_size"]), seed=int(config["seed"]))
    clean = evaluate_dataset(model, loaders["test"], criterion=nn.CrossEntropyLoss(), device=args.device)
    run_dir = checkpoint_path.parents[1]
    write_clean_outputs(run_dir, clean, class_names)
    print(json.dumps({"checkpoint": str(checkpoint_path), "accuracy": clean["accuracy"]}, indent=2))


def cmd_attack(args: argparse.Namespace) -> None:
    checkpoint_path = resolve_checkpoint(args)
    model, config, class_names = load_model_from_checkpoint(checkpoint_path, device=args.device)
    dataset = load_experiment_dataset(config, dataset_path=args.dataset_path, force_synthetic=args.synthetic)
    splits = split_dataset_from_config(dataset, config)
    loaders = make_loaders(splits, batch_size=args.batch_size or int(config["batch_size"]), seed=int(config["seed"]))
    attack_result = evaluate_attack(
        model,
        loaders["test"],
        attack_name=args.attack,
        spr_db=args.spr_db,
        epsilon=args.epsilon,
        pgd_steps=args.pgd_steps,
        step_size=args.step_size,
        device=args.device,
    )
    run_dir = checkpoint_path.parents[1]
    write_attack_outputs(run_dir, attack_result, class_names)
    update_summary(run_dir, attacks_completed=[f"{args.attack}@{args.spr_db:g}dB"])
    print(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "attack": args.attack,
                "spr_db": args.spr_db,
                "robust_accuracy": attack_result["adv_accuracy"],
                "asr": attack_result["attack_success_rate"],
            },
            indent=2,
        )
    )


def cmd_make_figures(args: argparse.Namespace) -> None:
    run_dir = find_latest_run(args.output_dir) if args.latest or args.run_dir is None else Path(args.run_dir)
    manifest = generate_report_figures(run_dir, save_pdf=args.save_pdf)
    update_summary(run_dir, figures=manifest["generated"])
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def load_experiment_dataset(
    config: dict[str, Any],
    *,
    dataset_path: str | None = None,
    force_synthetic: bool = False,
) -> IQDataset:
    subset = config.get("subset")
    seed = int(config.get("seed", 42))
    if force_synthetic or bool(config.get("synthetic", False)):
        num_classes = int(config.get("num_classes", 4))
        base_mods = ["BPSK", "QPSK", "8PSK", "16QAM", "AM-DSB", "GFSK", "PAM4", "QAM64"]
        modulations = base_mods[:num_classes]
        samples_per_combination = max(2, int(np.ceil((subset or 512) / (len(modulations) * 4))))
        dataset = generate_synthetic_iq_dataset(
            samples_per_combination=samples_per_combination,
            sample_length=int(config.get("sample_length", 128)),
            modulations=modulations,
            seed=seed,
        )
        if subset is not None and int(subset) < dataset.num_examples:
            return dataset.take(np.arange(int(subset)), source="synthetic-subset")
        return dataset

    if dataset_path is None:
        raise ValueError("A real RadioML run requires --dataset-path, or use --synthetic.")
    return load_radioml2016a(dataset_path, subset=subset, seed=seed)


def split_dataset_from_config(dataset: IQDataset, config: dict[str, Any]):
    split_cfg = config.get("split", {}) or {}
    return split_dataset(
        dataset,
        train_size=float(split_cfg.get("train", 0.6)),
        val_size=float(split_cfg.get("val", 0.2)),
        test_size=float(split_cfg.get("test", 0.2)),
        seed=int(config.get("seed", 42)),
    )


def make_loaders(splits: Any, *, batch_size: int, seed: int) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(to_tensor_dataset(splits.train), batch_size=batch_size, shuffle=True, generator=generator),
        "val": DataLoader(to_tensor_dataset(splits.val), batch_size=batch_size, shuffle=False),
        "test": DataLoader(to_tensor_dataset(splits.test), batch_size=batch_size, shuffle=False),
    }


def to_tensor_dataset(dataset: IQDataset) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(dataset.samples).float(),
        torch.from_numpy(dataset.labels).long(),
        torch.from_numpy(dataset.snrs).long(),
    )


def evaluate_dataset(
    model: nn.Module,
    loader: DataLoader,
    *,
    criterion: nn.Module,
    device: str | torch.device | None,
) -> dict[str, Any]:
    aggregate = evaluate_model(model, loader, criterion=criterion, device=device)
    y_true, y_pred, snrs, samples = predict_labels(model, loader, device=device)
    return {
        "accuracy": float(aggregate["accuracy"]),
        "loss": float(aggregate["loss"]),
        "y_true": y_true,
        "y_pred": y_pred,
        "snrs": snrs,
        "samples": samples,
        "accuracy_by_snr": accuracy_by_snr(y_true, y_pred, snrs),
    }


@torch.no_grad()
def predict_labels(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str | torch.device | None,
    smoothing_sigma: float | None = None,
    smoothing_samples: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    resolved = resolve_device(device)
    model.to(resolved)
    model.eval()
    y_true_parts, y_pred_parts, snr_parts, sample_parts = [], [], [], []
    for batch in loader:
        x = batch[0].to(resolved)
        y = batch[1].to(resolved)
        logits = (
            predict_with_smoothing(model, x, sigma=float(smoothing_sigma), n_samples=smoothing_samples)
            if smoothing_sigma is not None and smoothing_sigma > 0
            else model(x)
        )
        y_true_parts.append(y.detach().cpu().numpy())
        y_pred_parts.append(logits.argmax(dim=1).detach().cpu().numpy())
        snr_parts.append(batch[2].detach().cpu().numpy())
        sample_parts.append(batch[0].detach().cpu().numpy())
    return (
        np.concatenate(y_true_parts),
        np.concatenate(y_pred_parts),
        np.concatenate(snr_parts),
        np.concatenate(sample_parts),
    )


def evaluate_attack(
    model: nn.Module,
    loader: DataLoader,
    *,
    attack_name: str,
    spr_db: float | None,
    epsilon: float | None,
    pgd_steps: int,
    step_size: float | None,
    device: str | torch.device | None,
) -> dict[str, Any]:
    resolved = resolve_device(device)
    model.to(resolved)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    y_true_parts, clean_pred_parts, adv_pred_parts, snr_parts = [], [], [], []
    clean_parts, adv_parts, perturb_parts = [], [], []

    for batch in loader:
        x = batch[0].to(resolved)
        y = batch[1].to(resolved)
        clean_logits = model(x)
        if attack_name == "fgsm":
            x_adv, perturbation = fgsm_attack(model, x, y, criterion, spr_db=spr_db, epsilon=epsilon)
        elif attack_name == "pgd":
            x_adv, perturbation = pgd_attack(
                model,
                x,
                y,
                criterion,
                spr_db=spr_db,
                epsilon=epsilon,
                steps=pgd_steps,
                step_size=step_size,
            )
        else:
            raise ValueError(f"Unsupported attack: {attack_name}")
        adv_logits = model(x_adv)
        y_true_parts.append(y.detach().cpu().numpy())
        clean_pred_parts.append(clean_logits.argmax(dim=1).detach().cpu().numpy())
        adv_pred_parts.append(adv_logits.argmax(dim=1).detach().cpu().numpy())
        snr_parts.append(batch[2].detach().cpu().numpy())
        clean_parts.append(x.detach().cpu())
        adv_parts.append(x_adv.detach().cpu())
        perturb_parts.append(perturbation.detach().cpu())

    y_true = np.concatenate(y_true_parts)
    clean_pred = np.concatenate(clean_pred_parts)
    adv_pred = np.concatenate(adv_pred_parts)
    snrs = np.concatenate(snr_parts)
    clean_tensor = torch.cat(clean_parts, dim=0)
    adv_tensor = torch.cat(adv_parts, dim=0)
    perturb_tensor = torch.cat(perturb_parts, dim=0)
    return {
        "attack": attack_name,
        "spr_db": spr_db,
        "clean_accuracy": overall_accuracy(y_true, clean_pred),
        "adv_accuracy": overall_accuracy(y_true, adv_pred),
        "attack_success_rate": attack_success_rate(y_true, clean_pred, adv_pred),
        "y_true": y_true,
        "clean_pred": clean_pred,
        "adv_pred": adv_pred,
        "snrs": snrs,
        "clean_samples": clean_tensor.numpy(),
        "adv_samples": adv_tensor.numpy(),
        "perturbation": perturb_tensor.numpy(),
        "accuracy_by_snr": robust_accuracy_by_snr(y_true, adv_pred, snrs, attack=attack_name, spr_db=spr_db),
        "mean_spr_db": float(compute_spr_db(clean_tensor, perturb_tensor).item()),
        "mean_evm": float(compute_evm(clean_tensor, adv_tensor)),
        "communication": communication_summary(
            clean_tensor,
            adv_tensor,
            perturb_tensor,
            attack=attack_name,
            spr_db_target=spr_db,
        ),
    }


def fit_fgsm_adversarial(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    device: str | torch.device | None,
    output_dir: Path,
    model_name: str,
    class_names: list[str],
    config: dict[str, Any],
    metadata: dict[str, Any],
    adv_spr_db: float,
    adv_weight: float,
) -> dict[str, Any]:
    resolved = resolve_device(device)
    model.to(resolved)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    best_epoch = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_accuracy": []}
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for batch in train_loader:
            x = batch[0].to(resolved)
            y = batch[1].to(resolved)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = fgsm_adversarial_training_loss(
                model,
                x,
                y,
                criterion,
                adv_spr_db=adv_spr_db,
                adv_weight=adv_weight,
            )
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * y.size(0)
            total += int(y.size(0))
        val_metrics = evaluate_model(model, val_loader, criterion=criterion, device=resolved)
        history["train_loss"].append(total_loss / max(total, 1))
        history["val_accuracy"].append(float(val_metrics["accuracy"]))
        if val_metrics["accuracy"] > best_acc:
            best_acc = float(val_metrics["accuracy"])
            best_epoch = epoch
            save_checkpoint(
                checkpoints_dir / "best_model.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_acc,
                model_name=model_name,
                class_names=class_names,
                config=config,
                metadata={**metadata, "adv_train": "fgsm", "checkpoint_type": "best"},
                extra_state={"history": history},
            )
        save_checkpoint(
            checkpoints_dir / "last_model.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_metric=best_acc,
            model_name=model_name,
            class_names=class_names,
            config=config,
            metadata={**metadata, "adv_train": "fgsm", "checkpoint_type": "last"},
            extra_state={"history": history, "best_epoch": best_epoch},
        )
    return {
        "history": history,
        "best_metric": best_acc,
        "best_epoch": best_epoch,
        "best_checkpoint_path": str(checkpoints_dir / "best_model.pt"),
        "last_checkpoint_path": str(checkpoints_dir / "last_model.pt"),
    }


def normalize_checkpoint_names(run_dir: Path, model_name: str) -> None:
    checkpoints_dir = run_dir / "checkpoints"
    best_src = checkpoints_dir / f"{model_name}_best.pt"
    last_src = checkpoints_dir / f"{model_name}_last.pt"
    if best_src.exists():
        shutil.copy2(best_src, checkpoints_dir / "best_model.pt")
    if last_src.exists():
        shutil.copy2(last_src, checkpoints_dir / "last_model.pt")


def resolve_checkpoint(args: argparse.Namespace) -> Path:
    if args.latest:
        run_dir = find_latest_run(args.output_dir)
        checkpoint = run_dir / "checkpoints" / "best_model.pt"
    elif args.checkpoint:
        checkpoint = Path(args.checkpoint)
    else:
        raise ValueError("Provide --checkpoint or --latest.")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    return checkpoint


def load_model_from_checkpoint(
    checkpoint_path: Path,
    *,
    device: str | torch.device | None,
) -> tuple[nn.Module, dict[str, Any], list[str]]:
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    config = normalize_config(checkpoint.get("config", {}))
    class_names = list(checkpoint.get("class_names") or [])
    num_classes = len(class_names) or int(config.get("num_classes", 4))
    model_name = str(checkpoint.get("model_name") or config.get("model", "cnn")).lower()
    if "simplecnn" in model_name:
        model_name = "cnn"
    if "resnet" in model_name:
        model_name = "resnet"
    model = create_model(
        model_name,
        num_classes=num_classes,
        sample_length=int(config.get("sample_length", 128)),
    )
    load_checkpoint(checkpoint_path, model=model, map_location="cpu")
    model.to(resolve_device(device))
    return model, config, class_names or [str(i) for i in range(num_classes)]


def write_clean_outputs(run_dir: Path, result: dict[str, Any], class_names: list[str] | tuple[str, ...]) -> None:
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"metric": "accuracy", "value": result["accuracy"]}]).to_csv(
        metrics_dir / "clean_accuracy.csv",
        index=False,
    )
    pd.DataFrame(result["accuracy_by_snr"]).to_csv(metrics_dir / "accuracy_by_snr.csv", index=False)
    per_class = per_class_accuracy(result["y_true"], result["y_pred"], class_names)
    pd.DataFrame([{"class": key, "accuracy": value} for key, value in per_class.items()]).to_csv(
        metrics_dir / "per_class_accuracy.csv",
        index=False,
    )
    cm = confusion_matrix(result["y_true"], result["y_pred"], len(class_names))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(metrics_dir / "confusion_matrix.csv")
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(metrics_dir / "confusion_matrix_clean.csv")
    np.save(metrics_dir / "confusion_matrix_clean.npy", cm)
    np.save(metrics_dir / "clean_iq.npy", result["samples"][: min(64, len(result["samples"]))])


def write_attack_outputs(run_dir: Path, result: dict[str, Any], class_names: list[str]) -> None:
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    attack_rows = result["accuracy_by_snr"]
    for row in attack_rows:
        row["robust_accuracy"] = row["accuracy"]
    existing = metrics_dir / "attack_metrics.csv"
    df = pd.DataFrame(attack_rows)
    if existing.exists():
        df = pd.concat([pd.read_csv(existing), df], ignore_index=True)
    df.to_csv(existing, index=False)
    pd.DataFrame([result["communication"]]).to_csv(metrics_dir / "communication_metrics.csv", index=False)
    np.save(metrics_dir / "confusion_matrix_attack.npy", confusion_matrix(result["y_true"], result["adv_pred"], len(class_names)))
    np.save(metrics_dir / "clean_iq.npy", result["clean_samples"][: min(64, len(result["clean_samples"]))])
    np.save(metrics_dir / "adv_iq.npy", result["adv_samples"][: min(64, len(result["adv_samples"]))])


def evaluate_configured_defenses(
    model: nn.Module,
    loader: DataLoader,
    config: dict[str, Any],
    device: str | torch.device | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for defense in config.get("defenses", []) or []:
        if defense.get("name") != "gaussian_noise":
            continue
        sigma = float(defense.get("sigma", 0.01))
        y_true, y_pred, _snrs, _samples = predict_labels(
            model,
            loader,
            device=device,
            smoothing_sigma=sigma,
            smoothing_samples=int(defense.get("n_samples", 5)),
        )
        rows.append({"defense": "gaussian_noise", "sigma": sigma, "accuracy": overall_accuracy(y_true, y_pred)})
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def update_summary(
    run_dir: Path,
    *,
    attacks_completed: list[str] | None = None,
    figures: list[str] | None = None,
) -> None:
    path = run_dir / "summary.json"
    summary = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            summary = json.load(f)
    if attacks_completed:
        existing = list(summary.get("attacks_completed", []))
        for item in attacks_completed:
            if item not in existing:
                existing.append(item)
        summary["attacks_completed"] = existing
    if figures is not None:
        summary["figures"] = figures
    write_json(path, summary)


if __name__ == "__main__":
    raise SystemExit(main())
