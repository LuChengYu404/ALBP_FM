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


class SinusoidalTimeEmbedding(nn.Module):
    """正弦时间编码嵌入"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        """
        生成正弦时间编码
        t: (batch,) 或 (batch, 1) - 时间步 [0, 1]
        返回: (batch, dim) - 时间嵌入
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        elif t.dim() == 0:
            t = t.unsqueeze(0).unsqueeze(-1)
        
        device = t.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        
        return emb


class UNetBlock(nn.Module):
    """U-Net基础块 - 使用线性层"""
    def __init__(self, in_dim, out_dim, time_emb_dim, is_down=True):
        super().__init__()
        self.is_down = is_down
        
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        
        self.time_proj = nn.Linear(time_emb_dim, out_dim)
        
        if is_down:
            # 下采样：减少维度
            self.downsample = nn.Linear(out_dim, out_dim // 2)
        else:
            # 上采样：增加维度（在外部完成）
            pass
        
        self.norm1 = nn.LayerNorm(out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.activation = nn.SiLU()
    
    def forward(self, x, t_emb):
        # 确保x是2D: (B, dim)
        if x.dim() == 3:
            x = x.squeeze(1)  # (B, 1, dim) -> (B, dim)
        
        # 第一个线性块
        x = self.linear1(x)  # (B, in_dim) -> (B, out_dim)
        x = self.norm1(x)
        x = self.activation(x)
        
        # 时间嵌入投影并相加
        t_emb = self.time_proj(t_emb)  # (B, time_emb_dim) -> (B, out_dim)
        x = x + t_emb
        
        # 第二个线性块
        x = self.linear2(x)  # (B, out_dim) -> (B, out_dim)
        x = self.norm2(x)
        x = self.activation(x)
        
        # 下采样或返回
        if self.is_down:
            skip = x  # (B, out_dim)
            x = self.downsample(x)  # (B, out_dim) -> (B, out_dim//2)
            return x, skip
        else:
            return x


class UNetVelocityNet(nn.Module):
    """基于U-Net的速度场网络 - 使用线性层"""
    def __init__(self, num_tasks=50, num_stations=30, base_channels=24, time_emb_dim=64):
        super().__init__()
        self.num_tasks = num_tasks
        self.num_stations = num_stations
        self.time_emb_dim = time_emb_dim
        input_dim = num_tasks * num_stations
        
        # 时间嵌入
        self.time_embedding = SinusoidalTimeEmbedding(time_emb_dim)
        
        # 计算各层维度
        dim1 = base_channels * num_stations  # 第一层维度
        dim2 = base_channels * num_stations // 2  # 第二层维度
        dim3 = base_channels * num_stations // 4  # 第三层维度
        dim_bottleneck = base_channels * num_stations // 8  # 瓶颈层维度
        
        # 输入投影
        self.input_proj = nn.Linear(input_dim, dim1)
        
        # 编码器（下采样）
        self.down1 = UNetBlock(dim1, dim1, time_emb_dim, is_down=True)
        self.down2 = UNetBlock(dim1 // 2, dim2, time_emb_dim, is_down=True)
        self.down3 = UNetBlock(dim2 // 2, dim3, time_emb_dim, is_down=True)
        
        # 瓶颈层
        self.bottleneck = nn.Sequential(
            nn.Linear(dim3 // 2, dim_bottleneck),
            nn.LayerNorm(dim_bottleneck),
            nn.SiLU(),
            nn.Linear(dim_bottleneck, dim3 // 2),
            nn.LayerNorm(dim3 // 2),
            nn.SiLU(),
        )
        
        # 上采样层（用于在cat之前将x扩展到skip的维度）
        self.upsample3 = nn.Linear(dim3 // 2, dim3)
        self.upsample2 = nn.Linear(dim2, dim2)
        self.upsample1 = nn.Linear(dim1, dim1)
        
        # 解码器（上采样）- 注意输入维度需要包含skip连接的维度
        self.up3 = UNetBlock(dim3 * 2, dim2, time_emb_dim, is_down=False)
        self.up2 = UNetBlock(dim2 * 2, dim1, time_emb_dim, is_down=False)
        self.up1 = UNetBlock(dim1 * 2, dim1, time_emb_dim, is_down=False)
        
        # 输出投影
        self.output_proj = nn.Linear(dim1, input_dim)
    
    def forward(self, t, x):
        """
        t: (batch,) 或 (batch, 1) - 时间步
        x: (batch, num_tasks, num_stations) - 数据
        """
        batch_size = x.shape[0]
        
        # 时间嵌入
        t_emb = self.time_embedding(t)  # (batch, time_emb_dim)
        
        # 展平输入: (B, T, S) -> (B, T*S)
        x = x.view(batch_size, -1)
        
        # 输入投影
        x = self.input_proj(x)  # (B, dim1)
        
        # 编码器
        x, skip1 = self.down1(x, t_emb)  # x: (B, dim1//2), skip1: (B, dim1)
        x, skip2 = self.down2(x, t_emb)  # x: (B, dim2//2), skip2: (B, dim2)
        x, skip3 = self.down3(x, t_emb)  # x: (B, dim3//2), skip3: (B, dim3)
        
        # 瓶颈层
        x = self.bottleneck(x)  # (B, dim3//2)
        
        # 解码器（带跳跃连接）
        # 上采样x到skip3的维度，然后cat，再通过up3
        x = self.upsample3(x)  # (B, dim3//2) -> (B, dim3)
        x = torch.cat([x, skip3], dim=-1)  # (B, dim3*2)
        x = self.up3(x, t_emb)  # (B, dim3*2) -> (B, dim2)
        
        # 上采样x（保持维度），然后cat skip2，再通过up2
        x = self.upsample2(x)  # (B, dim2) -> (B, dim2)
        x = torch.cat([x, skip2], dim=-1)  # (B, dim2*2)
        x = self.up2(x, t_emb)  # (B, dim2*2) -> (B, dim1)
        
        # 上采样x（保持维度），然后cat skip1，再通过up1
        x = self.upsample1(x)  # (B, dim1) -> (B, dim1)
        x = torch.cat([x, skip1], dim=-1)  # (B, dim1*2)
        x = self.up1(x, t_emb)  # (B, dim1*2) -> (B, dim1)
        
        # 输出投影
        x = self.output_proj(x)  # (B, T*S)
        
        # 重塑输出: (B, T*S) -> (B, T, S)
        x = x.view(batch_size, self.num_tasks, self.num_stations)
        
        return x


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


class FlowMatchingModule(pl.LightningModule):
    """PyTorch Lightning模块 - Flow Matching with U-Net"""
    def __init__(
        self,
        num_tasks=50,
        num_stations=30,
        base_channels=24,
        time_emb_dim=64,
        lr=1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        self.num_tasks = num_tasks
        self.num_stations = num_stations
        self.lr = lr
        
        # U-Net速度场网络
        self.model = UNetVelocityNet(
            num_tasks, num_stations, base_channels, time_emb_dim
        )
        
        # Flow Matching组件
        self.path = CondOTProbPath()
        self.solver = ODESolver(self.model)
        self.fm_loss = nn.MSELoss()
    
    def forward(self, t, x):
        """前向传播"""
        return self.model(t, x)
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        x1 = batch
        batch_size = x1.shape[0]
        
        x0 = torch.rand_like(x1)
        t = torch.rand(batch_size, device=self.device)
        
        sample = self.path.sample(x_0=x0, x_1=x1, t=t)
        xt, ut = sample.x_t, sample.dx_t
        
        vt = self.model(t, xt)
        loss = self.fm_loss(vt, ut)
        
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
        # 暂时禁用scheduler，与FM.py保持一致
        # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        #     optimizer, mode='min', factor=0.5, patience=5, verbose=True
        # )
        return {
            'optimizer': optimizer,
            # 'lr_scheduler': {
            #     'scheduler': scheduler,
            #     'monitor': 'val_loss'
            # }
        }
    
    def generate(self, num_samples=1, num_steps=100):
        """生成新解"""
        self.eval()
        with torch.no_grad():
            x0 = torch.rand(
                num_samples, self.num_tasks, self.num_stations, device=self.device
            )
            
            x = self.solver.sample(
                x_init=x0,
                step_size=1.0/num_steps,
                time_grid=torch.linspace(0, 1, num_steps+1, device=self.device)
            )
        return x.cpu().numpy()

