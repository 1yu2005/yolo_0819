# -*- coding: utf-8 -*-
"""
PS:原本的训练代码可以参考 "D:\AI_Course\0819_yolo_2\0819_cv_yolo微调.md"  更加简洁

YOLO11 高速公路设施标注数据 微调训练脚本
- 基于本地 yolo_train_data（50 张人工标注，33 类高速公路设施）微调
- 自动按固定 seed 划分 train/val（默认 80/20），保证多组实验可复现对比
- 训练过程打印每 epoch loss，结束后打印 mAP50 / mAP50-95 / P / R
- 自动生成 loss 趋势图（loss_curve.png）与各 metrics 图（plots=True）
- 每组实验的关键指标自动追加写入 experiments_summary.csv，便于汇总实验记录

用法示例（在 venv 激活状态下，进入 homework_code 目录执行）：
    python train.py                            # 默认参数
    python train.py --epochs 150 --batch 16 --lr 0.001 --name exp2
    python train.py --epochs 200 --batch 8 --imgsz 1024 --lr 0.003 --lrf 0.01 --optimizer AdamW --patience 40 --name exp3
"""
import argparse
import os
import random
import glob
import time

import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from ultralytics import YOLO

# 路径配置
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(current_dir, 'yolo_train_data')
images_dir = os.path.join(data_dir, 'images')
model_path = os.path.join(current_dir, 'yolo11n.pt')
data_yaml = os.path.join(current_dir, 'data.yaml')
results_dir = os.path.join(current_dir, 'train_results')
os.makedirs(results_dir, exist_ok=True)


def split_dataset(seed, val_ratio):
    """按固定 seed 重新划分 train/val，生成绝对路径的 train.txt / val.txt。
    始终基于 images/ 当前全量图片重新划分并覆盖，确保新增数据自动纳入训练/验证。"""
    imgs = sorted(glob.glob(os.path.join(images_dir, '*.jpg')) +
                  glob.glob(os.path.join(images_dir, '*.png')))
    if len(imgs) == 0:
        raise RuntimeError(f'未在 {images_dir} 找到图片，请检查数据目录')
    train_txt = os.path.join(data_dir, 'train.txt')
    val_txt = os.path.join(data_dir, 'val.txt')
    random.seed(seed)
    random.shuffle(imgs)
    n_val = max(1, int(len(imgs) * val_ratio))
    val_imgs, train_imgs = imgs[:n_val], imgs[n_val:]
    with open(train_txt, 'w', encoding='utf-8') as f:
        f.write('\n'.join(os.path.abspath(p).replace('\\', '/') for p in train_imgs))
    with open(val_txt, 'w', encoding='utf-8') as f:
        f.write('\n'.join(os.path.abspath(p).replace('\\', '/') for p in val_imgs))
    return len(train_imgs), len(val_imgs)


def main():
    # ---------------- 参数解析 ----------------
    parser = argparse.ArgumentParser(description='YOLO11 高速公路设施微调')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch', type=int, default=16, help='批大小（RTX 5060 8G 建议 8~32）')
    parser.add_argument('--imgsz', type=int, default=640, help='输入图像尺寸')
    parser.add_argument('--lr', type=float, default=0.01, help='初始学习率 lr0')
    parser.add_argument('--lrf', type=float, default=0.01, help='最终学习率系数')
    parser.add_argument('--name', type=str, default='exp1', help='本次实验名（保存目录名）')
    parser.add_argument('--device', type=str, default='0', help='训练设备，0 表示第一块 GPU，cpu 表示 CPU')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='验证集占比')
    parser.add_argument('--seed', type=int, default=42, help='数据划分随机种子')
    parser.add_argument('--patience', type=int, default=30, help='早停轮数')
    parser.add_argument('--workers', type=int, default=0,
                        help='数据加载线程数；Windows 下建议保持 0（小数据集单进程足够，避免多进程/cache 锁问题）')
    parser.add_argument('--optimizer', type=str, default='AdamW',
                        help="优化器；显式指定(如 AdamW/SGD)时 lr0 才生效；填 auto 则由 ultralytics 自动确定 lr")
    args = parser.parse_args()

    run_dir = os.path.join(results_dir, args.name)

    # ---------------- 1. 数据划分 ----------------
    n_train, n_val = split_dataset(args.seed, args.val_ratio)
    print(f'数据: train={n_train} 张, val={n_val} 张, seed={args.seed}, val_ratio={args.val_ratio}')
    print(f'当前实验: {args.name} | epochs={args.epochs} batch={args.batch} imgsz={args.imgsz} '
          f'lr0={args.lr} lrf={args.lrf} device={args.device} workers={args.workers}')

    # ---------------- 2. 加载模型并训练 ----------------
    print('加载预训练模型 yolo11n.pt ...')
    model = YOLO(model_path)

    print('开始训练...')
    t0 = time.time()
    try:
        results = model.train(
            data=data_yaml,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            lr0=args.lr,
            lrf=args.lrf,
            optimizer=args.optimizer,
            device=args.device,
            workers=args.workers,
            project=results_dir,
            name=args.name,
            exist_ok=True,
            verbose=True,        # 终端实时打印每 epoch loss
            save=True,
            save_period=1,
            patience=args.patience,
            cache=False,
            plots=True,          # 生成 confusion_matrix / PR / F1 等 metrics 图
        )
        elapsed = time.time() - t0
        print(f'\n训练完成，耗时 {elapsed:.1f}s')

        # ---------------- 3. 提取每 epoch loss 并绘制趋势图 ----------------
        csv_path = os.path.join(run_dir, 'results.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            loss_cols = [c for c in df.columns if 'loss' in c]
            print('\n========== 每 epoch loss 变化 ==========')
            print(df[['epoch'] + loss_cols].to_string(index=False))

            fig, ax = plt.subplots(figsize=(10, 6))
            for c in loss_cols:
                ax.plot(df['epoch'], df[c], marker='.', label=c)
            ax.set_xlabel('epoch')
            ax.set_ylabel('loss')
            ax.set_title(f'Training Loss Curves - {args.name}')
            ax.legend()
            ax.grid(alpha=0.3)
            loss_png = os.path.join(run_dir, 'loss_curve.png')
            fig.tight_layout()
            fig.savefig(loss_png, dpi=150)
            print(f'loss 趋势图已保存: {loss_png}')
        else:
            loss_cols = []
            print(f'警告: 未找到 {csv_path}，跳过 loss 趋势图')

        # ---------------- 4. 汇总验证指标 ----------------
        m = model.metrics
        map50 = float(m.box.map50)
        map50_95 = float(m.box.map)
        precision = float(m.box.mp)
        recall = float(m.box.mr)
        final_loss = ''
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            last = df.iloc[-1]
            final_loss = ' | '.join(f'{c}={last[c]:.4f}' for c in loss_cols)
        print('\n========== 最终验证指标 ==========')
        print(f'mAP50   : {map50:.4f}')
        print(f'mAP50-95: {map50_95:.4f}')
        print(f'P       : {precision:.4f}')
        print(f'R       : {recall:.4f}')
        if final_loss:
            print(f'末轮 {final_loss}')

        # ---------------- 5. 追加实验记录 ----------------
        summary_csv = os.path.join(results_dir, 'experiments_summary.csv')
        row = {
            'experiment': args.name,
            'epochs': args.epochs,
            'batch': args.batch,
            'imgsz': args.imgsz,
            'lr0': args.lr,
            'lrf': args.lrf,
            'data': f'{n_train} train / {n_val} val',
            'device': args.device,
            'mAP50': round(map50, 4),
            'mAP50-95': round(map50_95, 4),
            'P': round(precision, 4),
            'R': round(recall, 4),
            'final_loss': final_loss,
            'loss_curve': os.path.join(run_dir, 'loss_curve.png'),
            'best_pt': os.path.join(run_dir, 'best.pt'),
        }
        if not os.path.exists(summary_csv):
            df_out = pd.DataFrame([row])
        else:
            old = pd.read_csv(summary_csv)
            # 同名实验覆盖旧记录
            old = old[old['experiment'] != args.name]
            df_out = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
        try:
            df_out.to_csv(summary_csv, index=False, encoding='utf-8-sig')
            print(f'\n实验记录已追加: {summary_csv}')
        except PermissionError:
            fallback = os.path.join(results_dir, f'experiments_summary_{args.name}.csv')
            df_out.to_csv(fallback, index=False, encoding='utf-8-sig')
            print(f'\n[警告] {summary_csv} 正被其他程序(WPS/Excel)占用，无法覆盖写入。')
            print(f'本次实验记录已保存到: {fallback}')
            print('请关闭占用该 CSV 的程序后，可将该备用文件内容手动合并进 experiments_summary.csv。')

        print('\n模型文件:')
        print(f'  best.pt: {os.path.join(run_dir, "best.pt")}')
        print(f'  last.pt: {os.path.join(run_dir, "last.pt")}')
        print('\n产物: results.csv(逐 epoch 指标) / loss_curve.png / 各 metrics 图 / best.pt')

    except Exception as e:
        import traceback
        print(f'训练过程出错: {e}')
        traceback.print_exc()


if __name__ == '__main__':
    main()
