#!/usr/bin/env python3
"""
利用不同规模训练数据的Flow Matching模型生成解，并通过t-SNE对比真实高质量解的分布。
输出：t-SNE散点图 + 指标汇总（JSON + NPZ）
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytorch_lightning as pl  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.spatial.distance import jensenshannon  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import pairwise_distances  # noqa: E402
from sklearn.neighbors import KernelDensity  # noqa: E402
from torch.utils.data import DataLoader, Dataset, random_split  # noqa: E402

from FM import FlowMatchingModule  # noqa: E402
from utils import process_model_output  # noqa: E402

# 统一字体，确保图中字符在不同环境下可用
# 优先使用 Times New Roman，如果系统没有则使用替代字体
plt.rcParams["font.serif"] = ["Times New Roman", "TeX Gyre Schola", "DejaVu Serif", "Noto Serif"]
plt.rcParams["font.family"] = "serif"
plt.rcParams["axes.unicode_minus"] = False


class SolutionArrayDataset(Dataset):
    """简单的Tensor数据集，直接返回FloatTensor。"""

    def __init__(self, data: np.ndarray):
        self.data = torch.tensor(data, dtype=torch.float32)

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.data[idx]


class ArrayDataModule(pl.LightningDataModule):
    """基于numpy数组的Lightning DataModule。"""

    def __init__(
        self,
        data: np.ndarray,
        batch_size: int = 64,
        val_ratio: float = 0.1,
        num_workers: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        self.data = data
        self.batch_size = batch_size
        self.val_ratio = val_ratio
        self.num_workers = num_workers
        self.seed = seed

    def setup(self, stage=None):
        dataset = SolutionArrayDataset(self.data)
        if len(dataset) < 2:
            raise ValueError("子集过小，至少需要2个样本。")
        val_size = max(1, int(len(dataset) * self.val_ratio))
        if val_size >= len(dataset):
            val_size = len(dataset) - 1
        train_size = len(dataset) - val_size
        generator = torch.Generator().manual_seed(self.seed)
        self.train_dataset, self.val_dataset = random_split(
            dataset, [train_size, val_size], generator=generator
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )


def prepare_subset(
    full_data: np.ndarray, ratio: float, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    subset_size = max(2, int(len(full_data) * ratio))
    if subset_size > len(full_data):
        subset_size = len(full_data)
    indices = rng.choice(len(full_data), size=subset_size, replace=False)
    return full_data[indices], indices


def init_trainer(max_epochs: int, accelerator: str, devices: int, deterministic: bool):
    return pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=devices,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
        enable_progress_bar=True,
        deterministic=deterministic,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
    )


def maybe_load_cached_model(
    cache_dir: Path,
    ratio_tag: str,
    num_tasks: int,
    num_stations: int,
    hidden_dim: int,
    lr: float,
) -> Tuple[FlowMatchingModule, bool]:
    ckpt_path = cache_dir / f"fm_subset_{ratio_tag}.pt"
    if ckpt_path.exists():
        model = FlowMatchingModule(
            num_tasks=num_tasks,
            num_stations=num_stations,
            hidden_dim=hidden_dim,
            lr=lr,
        )
        state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
        print(f"[缓存] 载入 {ckpt_path}")
        return model, True
    return None, False


def cache_model(model: FlowMatchingModule, cache_dir: Path, ratio_tag: str):
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cache_dir / f"fm_subset_{ratio_tag}.pt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"[缓存] 已保存 {ckpt_path}")


def train_or_load_model(
    subset: np.ndarray,
    ratio_tag: str,
    args,
    num_tasks: int,
    num_stations: int,
    accelerator: str,
    devices: int,
    deterministic: bool,
    cache_dir: Path,
    reuse_cache: bool,
) -> FlowMatchingModule:
    if reuse_cache:
        model, loaded = maybe_load_cached_model(
            cache_dir, ratio_tag, num_tasks, num_stations, args.hidden_dim, args.lr
        )
        if loaded:
            return model

    data_module = ArrayDataModule(
        subset,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    model = FlowMatchingModule(
        num_tasks=num_tasks,
        num_stations=num_stations,
        hidden_dim=args.hidden_dim,
        lr=args.lr,
    )
    trainer = init_trainer(
        max_epochs=args.max_epochs,
        accelerator=accelerator,
        devices=devices,
        deterministic=deterministic,
    )
    trainer.fit(model, datamodule=data_module)
    cache_model(model, cache_dir, ratio_tag)
    return model


def postprocess_samples(samples: np.ndarray) -> np.ndarray:
    processed = [process_model_output(sample) for sample in samples]
    return np.stack(processed)


def compute_metrics(real_flat: np.ndarray, gen_flat: np.ndarray) -> Dict[str, float]:
    """计算生成样本与真实样本之间的多种分布距离指标"""
    metrics = {}

    # 1. 中心偏移（Centroid Shift）
    centroid_shift = float(
        np.linalg.norm(real_flat.mean(axis=0) - gen_flat.mean(axis=0))
    )
    metrics["centroid_shift"] = centroid_shift

    # 2. 协方差距离（Covariance Gap）
    cov_real = np.cov(real_flat, rowvar=False)
    cov_gen = np.cov(gen_flat, rowvar=False)
    cov_gap = float(np.linalg.norm(cov_real - cov_gen, ord="fro"))
    metrics["cov_gap"] = cov_gap

    # 3. 最近邻距离（Mean Nearest Real Distance）
    dist_matrix = pairwise_distances(gen_flat, real_flat, metric="euclidean")
    nn_dist = float(dist_matrix.min(axis=1).mean())
    metrics["mean_nearest_real_dist"] = nn_dist

    # 4. Wasserstein距离（1D - 基于第一主成分）
    try:
        # 对每个维度计算Wasserstein距离，然后取平均
        w_distances = []
        n_dims = min(5, real_flat.shape[1])  # 只计算前5个维度避免计算量过大
        for i in range(n_dims):
            w_dist = stats.wasserstein_distance(real_flat[:, i], gen_flat[:, i])
            w_distances.append(w_dist)
        metrics["wasserstein_distance_mean"] = float(np.mean(w_distances))
        metrics["wasserstein_distance_std"] = float(np.std(w_distances))
    except Exception as e:
        print(f"[警告] Wasserstein距离计算失败: {e}")
        metrics["wasserstein_distance_mean"] = float('nan')
        metrics["wasserstein_distance_std"] = float('nan')

    # 5. Sliced Wasserstein距离（多维近似）
    try:
        n_projections = 100
        sw_distances = []
        for _ in range(n_projections):
            # 随机投影方向
            direction = np.random.randn(real_flat.shape[1])
            direction = direction / np.linalg.norm(direction)
            # 投影数据
            real_proj = real_flat @ direction
            gen_proj = gen_flat @ direction
            # 计算1D Wasserstein距离
            sw_dist = stats.wasserstein_distance(real_proj, gen_proj)
            sw_distances.append(sw_dist)
        metrics["sliced_wasserstein_distance"] = float(np.mean(sw_distances))
    except Exception as e:
        print(f"[警告] Sliced Wasserstein距离计算失败: {e}")
        metrics["sliced_wasserstein_distance"] = float('nan')

    # 6. KL散度（基于KDE密度估计）
    try:
        # 使用PCA降维到2D便于KDE估计
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        real_pca = pca.fit_transform(real_flat)
        gen_pca = pca.transform(gen_flat)

        # 使用KDE估计密度
        kde_real = KernelDensity(bandwidth=0.5, kernel='gaussian')
        kde_gen = KernelDensity(bandwidth=0.5, kernel='gaussian')
        kde_real.fit(real_pca)
        kde_gen.fit(gen_pca)

        # 在真实数据点上评估两个密度
        log_dens_real_on_real = kde_real.score_samples(real_pca)
        log_dens_gen_on_real = kde_gen.score_samples(real_pca)

        # 计算KL散度: KL(P||Q) = E_P[log P - log Q]
        kl_divergence = float(np.mean(log_dens_real_on_real - log_dens_gen_on_real))
        metrics["kl_divergence"] = kl_divergence
    except Exception as e:
        print(f"[警告] KL散度计算失败: {e}")
        metrics["kl_divergence"] = float('nan')

    # 7. Jensen-Shannon散度（对称版本的KL散度）
    try:
        # 基于直方图计算JS散度
        # 将数据离散化为直方图
        n_bins = 50
        hist_range = (
            min(real_flat.min(), gen_flat.min()),
            max(real_flat.max(), gen_flat.max())
        )

        # 只使用第一个维度来计算（降低复杂度）
        real_hist, _ = np.histogram(real_flat[:, 0], bins=n_bins, range=hist_range, density=True)
        gen_hist, _ = np.histogram(gen_flat[:, 0], bins=n_bins, range=hist_range, density=True)

        # 归一化
        real_hist = real_hist / (real_hist.sum() + 1e-10)
        gen_hist = gen_hist / (gen_hist.sum() + 1e-10)

        # 计算JS散度
        js_divergence = float(jensenshannon(real_hist, gen_hist, base=2))
        metrics["js_divergence"] = js_divergence
    except Exception as e:
        print(f"[警告] JS散度计算失败: {e}")
        metrics["js_divergence"] = float('nan')

    # 8. Maximum Mean Discrepancy (MMD)
    try:
        def rbf_kernel(X, Y, gamma=1.0):
            """RBF核函数"""
            XX = np.sum(X**2, axis=1)[:, np.newaxis]
            YY = np.sum(Y**2, axis=1)[np.newaxis, :]
            XY = X @ Y.T
            distances_sq = XX + YY - 2 * XY
            return np.exp(-gamma * distances_sq)

        # 为了计算效率，使用子样本
        n_samples = min(500, len(real_flat), len(gen_flat))
        real_sub = real_flat[:n_samples]
        gen_sub = gen_flat[:n_samples]

        # 计算核矩阵
        K_real_real = rbf_kernel(real_sub, real_sub)
        K_gen_gen = rbf_kernel(gen_sub, gen_sub)
        K_real_gen = rbf_kernel(real_sub, gen_sub)

        # MMD^2 = E[K(x,x')] + E[K(y,y')] - 2E[K(x,y)]
        mmd_sq = (K_real_real.sum() - np.trace(K_real_real)) / (n_samples * (n_samples - 1))
        mmd_sq += (K_gen_gen.sum() - np.trace(K_gen_gen)) / (n_samples * (n_samples - 1))
        mmd_sq -= 2 * K_real_gen.mean()

        metrics["mmd"] = float(np.sqrt(max(0, mmd_sq)))
    except Exception as e:
        print(f"[警告] MMD计算失败: {e}")
        metrics["mmd"] = float('nan')

    return metrics


def compute_tsne(
    real_flat: np.ndarray,
    gen_dict: Dict[str, np.ndarray],
    seed: int,
    perplexity: float,
) -> Tuple[np.ndarray, np.ndarray]:
    data_chunks: List[np.ndarray] = [real_flat]
    labels: List[str] = ["real"] * len(real_flat)

    for label, array in gen_dict.items():
        data_chunks.append(array)
        labels.extend([label] * len(array))

    all_data = np.vstack(data_chunks)
    max_perplexity = max(5, min(perplexity, len(all_data) - 1))
    tsne = TSNE(
        n_components=2,
        perplexity=max_perplexity,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    )
    coords = tsne.fit_transform(all_data)
    return coords, np.array(labels)


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    """按维度将坐标缩放到[0, 1]区间，避免某维度方差过大。"""
    mins = coords.min(axis=0, keepdims=True)
    maxs = coords.max(axis=0, keepdims=True)
    span = np.where((maxs - mins) == 0, 1.0, maxs - mins)
    return (coords - mins) / span


def plot_tsne(coords: np.ndarray, labels: np.ndarray, output_path: Path):
    unique_labels = list(dict.fromkeys(labels))
    palette = {
        "real": "#2E86AB",
        "subset_10": "#F18F01",
        "subset_50": "#C73E1D",
        "subset_100": "#6CC551",
    }
    sizes = {
        "real": 20,
        "subset_10": 22,
        "subset_50": 22,
        "subset_100": 22,
    }

    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    for label in unique_labels:
        idx = labels == label
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=sizes.get(label, 18),
            alpha=0.65 if label != "real" else 0.55,
            label=_label_to_text(label),
            c=palette.get(label, "#666666"),
            edgecolor="white",
            linewidth=0.3,
        )

    ax.set_xlabel("t-SNE dimension 1")
    ax.set_ylabel("t-SNE dimension 2")
    # ax.set_title("Flow Matching Solutions (Varying Training Sizes)")
    ax.legend(frameon=True, loc="best")
    ax.grid(alpha=0.2, linestyle="--")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _label_to_text(label: str) -> str:
    if label == "real":
        return "Ground Truth"
    if label.startswith("subset_"):
        ratio = label.split("_")[1]
        return f"Train {ratio}%"
    return label


def save_metrics(metrics: Dict[str, Dict[str, float]], output_path: Path):
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"[结果] 指标保存至 {output_path}")


def save_embeddings(coords: np.ndarray, labels: np.ndarray, output_path: Path):
    np.savez(output_path, coords=coords, labels=labels)
    print(f"[结果] t-SNE坐标保存至 {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="数据效率实验（t-SNE 可视化）")
    parser.add_argument(
        "--data-file",
        type=str,
        default="dataset/solutions/small/instance_n=20_2.npz",
        help="包含历史解的npz文件路径",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=[0.1, 0.5, 1.0],
        help="训练子集占比，例如 0.1 0.5 1.0",
    )
    parser.add_argument("--max-epochs", type=int, default=200, help="每个模型训练轮数")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--generated-points", type=int, default=400)
    parser.add_argument("--real-points", type=int, default=400)
    parser.add_argument("--num-steps", type=int, default=200, help="ODE求解步数")
    parser.add_argument("--perplexity", type=float, default=35.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/artifacts",
        help="输出目录（图像/指标/embeddings）",
    )
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="若存在缓存模型则复用，避免重复训练",
    )
    parser.add_argument(
        "--devices",
        type=int,
        default=1,
        help="Lightning Trainer使用的设备数量",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "model_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    deterministic = accelerator == "cpu"

    data = np.load(args.data_file)["data"]
    num_tasks, num_stations = data.shape[1], data.shape[2]
    rng = np.random.default_rng(args.seed)

    real_points = min(args.real_points, len(data))
    real_indices = rng.choice(len(data), size=real_points, replace=False)
    real_samples = data[real_indices]
    real_flat = real_samples.reshape(real_samples.shape[0], -1)

    gen_dict_flat: Dict[str, np.ndarray] = {}
    metrics: Dict[str, Dict[str, float]] = {}

    for ratio in args.ratios:
        ratio_tag = f"{int(ratio * 100):d}"
        label = f"subset_{ratio_tag}"
        subset, subset_idx = prepare_subset(data, ratio, rng)
        print(
            f"[训练] 训练比例 {ratio:.0%} -> 子集样本 {len(subset)}, "
            f"索引示例: {subset_idx[:5]}"
        )

        model = train_or_load_model(
            subset,
            ratio_tag,
            args,
            num_tasks,
            num_stations,
            accelerator,
            args.devices,
            deterministic,
            cache_dir,
            args.reuse_cache,
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()
        with torch.no_grad():
            raw_samples = model.generate(
                num_samples=args.generated_points, num_steps=args.num_steps
            )
        processed = postprocess_samples(raw_samples)
        gen_flat = processed.reshape(processed.shape[0], -1)
        gen_dict_flat[label] = gen_flat

        metrics[label] = compute_metrics(real_flat, gen_flat)
        print(f"[指标] {label}:")
        for metric_name, metric_value in metrics[label].items():
            print(f"  {metric_name}: {metric_value:.6f}")

    coords, labels = compute_tsne(
        real_flat, gen_dict_flat, seed=args.seed, perplexity=args.perplexity
    )
    coords = normalize_coords(coords)

    plot_tsne(coords, labels, output_dir / "tsne_data_efficiency.png")
    save_metrics(metrics, output_dir / "tsne_metrics.json")
    save_embeddings(coords, labels, output_dir / "tsne_embeddings.npz")
    print(f"[完成] 图像输出：{output_dir / 'tsne_data_efficiency.png'}")


if __name__ == "__main__":
    main()

