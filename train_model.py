import argparse
from FM import FlowMatchingModule, ALBPDataModule
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
import pytorch_lightning as pl


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Flow Matching for ALBP (PyTorch Lightning)')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'generate'],
                    help='运行模式: train 或 generate')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                    help='模型检查点路径（用于加载或恢复训练）')
    parser.add_argument('--epochs', type=int, default=10000, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-3, help='学习率')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--num_samples', type=int, default=10, help='生成解的数量')
    parser.add_argument('--num_steps', type=int, default=100, help='ODE求解步数')
    parser.add_argument('--instance_path', type=str, default=None,
                    help='ALBP实例路径（用于验证生成的解）')
    parser.add_argument('--accelerator', type=str, default='auto', 
                    help='加速器类型: auto, cpu, gpu, tpu')
    parser.add_argument('--devices', type=int, default=1, help='使用的设备数量')
    parser.add_argument('--solution_files', type=str, nargs='+',
                    default=['dataset/solutions/small/instance_n=20_2.npz'],
                    help='一个或多个npz解文件，用空格分隔')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        print("=" * 50)
        print("使用PyTorch Lightning训练Flow Matching模型")
        print("=" * 50)
        
        # 创建数据模块
        print("\n加载训练数据...")
        data_module = ALBPDataModule(
            solutions_files=args.solution_files,
            num_tasks=20,
            num_stations=20
        )
        
        # 创建模型
        print("创建Flow Matching模型...")
        model = FlowMatchingModule(
            num_tasks=20,
            num_stations=20,
            hidden_dim=256,
            lr=args.lr
        )
        
        # 配置回调
        checkpoint_callback = ModelCheckpoint(
            dirpath='checkpoints',
            filename='flow_matching-{epoch:02d}-{val_loss:.4f}',
            monitor='val_loss',
            mode='min',
            save_top_k=3,
            save_last=True
        )
    
        # 配置日志
        logger = TensorBoardLogger('lightning_logs', name='flow_matching')
        
        # 创建训练器
        trainer = pl.Trainer(
            max_epochs=args.epochs,
            accelerator=args.accelerator,
            devices=args.devices,
            callbacks=[checkpoint_callback],
            logger=logger,
            log_every_n_steps=10,
            enable_progress_bar=True,
            gradient_clip_val=1.0,  # 梯度裁剪，防止梯度爆炸
            gradient_clip_algorithm='norm'
        )
        
        # 训练
        print("\n开始训练...")
        trainer.fit(model, data_module, ckpt_path=args.checkpoint_path)
        
        print(f"\n训练完成！最佳模型保存在: {checkpoint_callback.best_model_path}")
        print(f"TensorBoard日志: lightning_logs/flow_matching")
        print("查看训练日志: tensorboard --logdir lightning_logs")