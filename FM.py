import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# Flow Matching库导入
from flow_matching.path import CondOTProbPath, AffineProbPath
from flow_matching.solver import ODESolver

# PyTorch Lightning导入
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger


class ALBPDataset(Dataset):
    """ALBP解数据集"""

    def __init__(self, solutions_files, num_tasks=50, num_stations=30):
        if isinstance(solutions_files, (str, Path)):
            solutions_files = [solutions_files]
        if not solutions_files:
            raise ValueError("solutions_files 不能为空")

        self.solutions_files = [str(Path(path)) for path in solutions_files]
        self.num_tasks = num_tasks
        self.num_stations = num_stations
        self.data = []
        self._load_data()

    def _load_data(self):
        arrays = []
        for file_path in self.solutions_files:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"找不到数据文件: {file_path}")
            data = np.load(path)["data"]
            arrays.append(data[:, :, : self.num_stations])

        if not arrays:
            raise RuntimeError("未成功加载任何训练数据")

        self.data = np.concatenate(arrays, axis=0)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.data[idx])


class ALBPDataModule(pl.LightningDataModule):
    """PyTorch Lightning数据模块"""

    def __init__(
        self,
        solutions_files,
        num_tasks=50,
        num_stations=30,
        batch_size=32,
        num_workers=4,
        train_split=0.9,
    ):
        super().__init__()
        self.solutions_files = solutions_files
        self.num_tasks = num_tasks
        self.num_stations = num_stations
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_split = train_split

    def setup(self, stage=None):
        """设置数据集"""
        full_dataset = ALBPDataset(
            self.solutions_files, self.num_tasks, self.num_stations
        )

        # 划分训练集和验证集
        train_size = int(len(full_dataset) * self.train_split)
        val_size = len(full_dataset) - train_size
        self.train_dataset, self.val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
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


class VelocityNet(nn.Module):
    """速度场网络，用于flow_matching库"""
    def __init__(self, num_tasks=50, num_stations=30, hidden_dim=256):
        super().__init__()
        self.num_tasks = num_tasks
        self.num_stations = num_stations
        input_dim = num_tasks * num_stations
        
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),  # +1 for time
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )
    
    def forward(self, t, x):
        """
        注意：flow_matching库要求forward的参数顺序为(t, x)
        t: (batch,) 或 (batch, 1) - 时间步
        x: (batch, ...) - 数据
        """
        batch_size = x.shape[0]
        x_flat = x.view(batch_size, -1)
        
        # 确保t是正确的形状
        if t.dim() == 1:
            t = t.unsqueeze(1)
        elif t.dim() == 0:
            t = t.unsqueeze(0).unsqueeze(0).expand(batch_size, 1)
            
        input_vec = torch.cat([x_flat, t], dim=1)
        output = self.net(input_vec)
        return output.view(batch_size, self.num_tasks, self.num_stations)


class FlowMatchingModule(pl.LightningModule):
    """PyTorch Lightning模块 - Flow Matching"""
    def __init__(self, num_tasks=50, num_stations=30, hidden_dim=256, lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        self.num_tasks = num_tasks
        self.num_stations = num_stations
        self.lr = lr
        
        # 速度场网络
        self.model = VelocityNet(num_tasks, num_stations, hidden_dim)
        
        # Flow Matching组件
        self.path = CondOTProbPath()
        self.solver = ODESolver(self.model)
        self.fm_loss = nn.MSELoss()
    
    def forward(self, t, x):
        """前向传播"""
        return self.model(t, x)
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        x1 = batch  # 目标数据（真实解）
        batch_size = x1.shape[0]
        
        # 采样源数据和时间步 - 使用均匀分布使范围与目标数据更匹配
        x0 = torch.rand_like(x1)
        t = torch.rand(batch_size, device=self.device)
        
        # 使用flow_matching路径采样
        sample = self.path.sample(x_0=x0, x_1=x1, t=t)
        xt, ut = sample.x_t, sample.dx_t
        
        # 预测速度场
        vt = self.model(t, xt)
        
        # 计算损失
        loss = self.fm_loss(vt, ut)
        
        # 记录指标
        self.log('train_loss', loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        x1 = batch
        batch_size = x1.shape[0]
        
        x0 = torch.rand_like(x1)
        t = torch.rand(batch_size, device=self.device)
        
        sample = self.path.sample(x_0=x0, x_1=x1, t=t)
        xt, ut = sample.x_t, sample.dx_t
        vt = self.model(t, xt)
        loss = self.fm_loss(vt, ut)
        
        self.log('val_loss', loss, prog_bar=True)
        return loss
    
    def configure_optimizers(self):
        """配置优化器"""
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        return {
            'optimizer': optimizer,
            # 'lr_scheduler': scheduler,
            'monitor': 'val_loss'
        }
    
    # def on_before_optimizer_step(self, optimizer):
    #     """在优化器步骤前检查梯度"""
    #     # 梯度裁剪，防止梯度爆炸
    #     torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
    
    def generate(self, num_samples=1, num_steps=100):
        """
        生成新解（使用flow_matching库的ODE求解器）
        
        参数:
        - num_samples: 生成解的数量
        - num_steps: ODE求解步数
        """
        self.eval()
        with torch.no_grad():
            x0 = torch.rand(num_samples, self.num_tasks, self.num_stations, device=self.device)
            
            # 使用flow_matching库的ODE求解器
            x = self.solver.sample(
                x_init=x0,
                step_size=1.0/num_steps,
                time_grid=torch.linspace(0, 1, num_steps+1, device=self.device)
            )
        return x.cpu().numpy()
