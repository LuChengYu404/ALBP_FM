#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from FM_new import FlowMatchingModule, ALBPDataModule
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import pytorch_lightning as pl


def load_config_for_size(n: int, config_dir: Path) -> DictConfig:
    """根据规模N从YAML加载训练配置"""
    config_path = config_dir / f"n{n}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"未找到配置文件: {config_path}")
    config: DictConfig = OmegaConf.load(config_path)
    required_keys = {"solutions_file", "num_tasks", "num_stations", "model_prefix"}
    missing = required_keys - set(config.keys())
    if missing:
        raise ValueError(f"配置文件 {config_path} 缺少字段: {', '.join(sorted(missing))}")
    return config


def _build_instance_path(base_path: Path, index: int) -> Path:
    stem = base_path.stem
    match = re.match(r"(.+?)_(\d+)$", stem)
    prefix = match.group(1) if match else stem
    return base_path.with_name(f"{prefix}_{index}{base_path.suffix}")


def resolve_solution_files(base_file: str, instance_indices=None):
    base_path = Path(base_file)
    instance_indices = sorted(set(instance_indices)) if instance_indices else None

    if not instance_indices:
        if not base_path.exists():
            raise FileNotFoundError(f"数据文件不存在: {base_file}")
        return [str(base_path.resolve())]

    files = []
    for idx in instance_indices:
        candidate = _build_instance_path(base_path, idx)
        if candidate.exists():
            files.append(str(candidate.resolve()))
        else:
            print(f"警告: 未找到实例 idx={idx} 文件 {candidate}, 已跳过")

    if not files:
        raise FileNotFoundError("未找到任何可用的实例数据文件")
    return files


def train_model_for_size(
    n: int,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-3,
    accelerator: str = "auto",
    devices: int = 1,
    checkpoint_dir: str = "scalability_ckpt",
    instance_indices=None,
    config_dir: str = "configs/scalability",
    base_channels: int = 48,
    time_emb_dim: int = 64,
):
    """为特定规模N训练FM模型（使用U-Net架构）"""

    config_dir_path = Path(config_dir)
    try:
        config = load_config_for_size(n, config_dir_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"错误: {exc}")
        return

    try:
        solution_files = resolve_solution_files(
            config["solutions_file"], instance_indices
        )
    except FileNotFoundError as exc:
        print(f"错误: {exc}")
        print(f"提示: 请先为N={n}生成solution数据")
        return

    print("=" * 60)
    print(f"训练Flow Matching模型 (U-Net) - N={n}")
    print(f"  任务数: {config['num_tasks']}")
    print(f"  工位数: {config['num_stations']}")
    print(f"  基础通道数: {base_channels}")
    print(f"  时间嵌入维度: {time_emb_dim}")
    print("  数据文件:")
    for path in solution_files:
        print(f"    - {path}")
    print("=" * 60)

    # 创建数据模块
    print("\n加载训练数据...")
    data_module = ALBPDataModule(
        solutions_files=solution_files,
        num_tasks=config["num_tasks"],
        num_stations=config["num_stations"],
        batch_size=batch_size,
        num_workers=4,
        train_split=0.9,
    )

    # 创建模型（使用U-Net架构）
    print(f"创建Flow Matching模型 (U-Net, base_channels={base_channels}, time_emb_dim={time_emb_dim})...")
    model = FlowMatchingModule(
        num_tasks=config["num_tasks"],
        num_stations=config["num_stations"],
        base_channels=base_channels,
        time_emb_dim=time_emb_dim,
        lr=lr,
    )

    # 配置回调
    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename=f"{config['model_prefix']}-unet-{{epoch:02d}}-{{val_loss:.4f}}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
    )

    # 配置日志
    logger = TensorBoardLogger(
        "lightning_logs", name=f"flow_matching_unet_n{n}"
    )

    # 创建训练器
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator=accelerator,
        devices=devices,
        callbacks=[checkpoint_callback],
        logger=logger,
        log_every_n_steps=10,
        enable_progress_bar=True,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
    )

    # 训练
    print("\n开始训练...")
    trainer.fit(model, data_module)

    print(f"\n{'='*60}")
    print(f"N={n} 训练完成！")
    print(f"最佳模型: {checkpoint_callback.best_model_path}")
    print(f"TensorBoard日志: lightning_logs/flow_matching_unet_n{n}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="为不同规模训练Flow Matching模型（U-Net架构）"
    )
    parser.add_argument(
        "--ns",
        type=int,
        nargs="+",
        default=[20, 50, 100],
        help="要训练的规模列表，例如 20 50 100",
    )
    parser.add_argument("--epochs", type=int, default=200, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=32, help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        help="加速器类型: auto, cpu, gpu",
    )
    parser.add_argument("--devices", type=int, default=1, help="使用的设备数量")
    parser.add_argument(
        "--instance-indices",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        help="要一起训练的实例编号，例如: --instance-indices 1 2",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="configs/scalability",
        help="YAML配置文件所在目录",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="scalability_ckpt",
        help="checkpoint保存目录",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=8,
        help="U-Net基础通道数",
    )
    parser.add_argument(
        "--time-emb-dim",
        type=int,
        default=64,
        help="时间嵌入维度",
    )

    args = parser.parse_args()

    for n in args.ns:
        try:
            train_model_for_size(
                n=n,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                accelerator=args.accelerator,
                devices=args.devices,
                checkpoint_dir=args.checkpoint_dir,
                instance_indices=args.instance_indices,
                config_dir=args.config_dir,
                base_channels=args.base_channels,
                time_emb_dim=args.time_emb_dim,
            )
        except Exception as e:
            print(f"\n错误: N={n} 训练失败: {e}")
            continue


if __name__ == "__main__":
    main()

