"""用 CIFAR-10 跑通 jiagou.py 里的 MAE。

CIFAR-10 是 6 万张 32×32 的真实照片，10 个类别，训练集 5 万、测试集 1 万。
图比 ImageNet 小，所以 patch 用 4×4（8×8 = 64 个 patch），网络也用较窄的 ViT。
结构与论文相同：编码器只看可见 patch，解码器补上 mask token，损失只算被遮住的 patch。

    /home/ygz/anaconda3/envs/aloha/bin/python train_cifar.py
    /home/ygz/anaconda3/envs/aloha/bin/python train_cifar.py --epochs 10 --batch-size 128

数据会下载到 ./data，损失曲线、重建图和权重写到 ./output_cifar。
"""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from jiagou import MaskedAutoencoder, cosine_lr, param_groups

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def parse_args():
    parser = argparse.ArgumentParser("在 CIFAR-10 上预训练 MAE")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./output_cifar")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--mask-ratio", type=float, default=0.75)
    parser.add_argument("--blr", type=float, default=1.5e-4, help="batch=256 时的学习率")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--subset", type=int, default=0, help="只用前若干张训练图，0 表示用全部 5 万张")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--show", type=int, default=8, help="重建图里画几张测试图")
    return parser.parse_args()


def set_chinese_font():
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "SimHei"):
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return


def prepare_cifar10(data_dir):
    """使用 data 目录里已经下好的 cifar-10-python.tar.gz，不重新下载。"""
    extracted = os.path.join(data_dir, "cifar-10-batches-py")
    archive = os.path.join(data_dir, "cifar-10-python.tar.gz")
    if os.path.isdir(extracted):
        return
    if not os.path.isfile(archive):
        raise FileNotFoundError(f"找不到 {archive}")
    import tarfile

    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(data_dir)


def build_loaders(args):
    prepare_cifar10(args.data_dir)
    train_tf = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    train_set = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=train_tf)
    test_set = datasets.CIFAR10(args.data_dir, train=False, download=False, transform=test_tf)
    if args.subset:
        train_set = Subset(train_set, list(range(args.subset)))

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, test_loader


def build_model():
    # 32×32 的图、4×4 的 patch。宽度和层数缩小了，计算方式和 jiagou.py 里的 ViT-B 相同。
    return MaskedAutoencoder(
        img_size=32,
        patch_size=4,
        embed_dim=192,
        depth=6,
        num_heads=3,
        decoder_embed_dim=128,
        decoder_depth=4,
        decoder_num_heads=4,
        norm_pix_loss=True,
    )


def train_one_epoch(model, loader, optimizer, device, epoch, args):
    model.train()
    total = 0.0
    steps = len(loader)
    for step, (images, _) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        lr = cosine_lr(
            optimizer,
            epoch + step / steps,
            args.epochs,
            args.warmup_epochs,
            args.blr,
            args.batch_size,
        )
        loss, _, _ = model(images, mask_ratio=args.mask_ratio)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.item()
        if step % 50 == 0 or step + 1 == steps:
            print(
                f"  epoch {epoch}  step {step:4d}/{steps}  "
                f"loss {loss.item():.4f}  lr {lr:.2e}"
            )
    return total / max(steps, 1)


@torch.no_grad()
def evaluate(model, loader, device, mask_ratio):
    model.eval()
    total = 0.0
    count = 0
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        loss, _, mask = model(images, mask_ratio=mask_ratio)
        # 按被遮住的 patch 数加权，避免最后一个不满的 batch 把平均值带偏。
        weight = mask.sum().item()
        total += loss.item() * weight
        count += weight
    return total / max(count, 1)


def denormalize(images):
    mean = images.new_tensor(CIFAR_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(CIFAR_STD).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


@torch.no_grad()
def reconstruct(model, images, mask_ratio):
    """返回原图顺序下的重建像素，以及 0/1 遮挡表。

    预测若在「每个 patch 减均值除标准差」的空间里，先乘回该 patch 的标准差、加回均值。
    可见格子用原图像素，被遮住的格子用预测，和论文里的重建图一致。
    """
    latent, mask, ids_restore = model.forward_encoder(images, mask_ratio)
    pred = model.forward_decoder(latent, ids_restore)
    target = model.patchify(images)
    if model.norm_pix_loss:
        mean = target.mean(dim=-1, keepdim=True)
        std = (target.var(dim=-1, keepdim=True) + 1e-6) ** 0.5
        pred = pred * std + mean
    keep = 1.0 - mask.unsqueeze(-1)
    composite = pred * (1.0 - keep) + target * keep
    return model.unpatchify(composite), mask


def masked_view(images, mask, patch_size):
    """把被遮住的 patch 涂成黑色，便于看出编码器实际看见了哪些块。"""
    batch, _, height, width = images.shape
    grid = height // patch_size
    table = mask.reshape(batch, 1, grid, grid).to(images.dtype)
    table = table.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    return images * (1.0 - table)


def save_loss_plot(history, path):
    plt.figure(figsize=(6, 4))
    epochs = list(range(1, len(history["train"]) + 1))
    plt.plot(epochs, history["train"], marker="o", label="训练")
    plt.plot(epochs, history["test"], marker="o", label="测试")
    plt.xlabel("epoch")
    plt.ylabel("遮挡 patch 的 MSE")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_recon_plot(model, loader, device, mask_ratio, path, n):
    images, labels = next(iter(loader))
    images = images[:n].to(device)
    names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]
    composite, mask = reconstruct(model, images, mask_ratio)
    original = denormalize(images).cpu()
    covered = masked_view(original, mask.cpu(), model.patch_size)
    rebuilt = denormalize(composite).cpu()

    fig, axes = plt.subplots(3, n, figsize=(1.6 * n, 5.2))
    rows = (original, covered, rebuilt)
    row_names = ("原图", "遮挡后", "重建")
    for row, (title, pics) in enumerate(zip(row_names, rows)):
        for col in range(n):
            ax = axes[row, col]
            ax.imshow(pics[col].permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(names[int(labels[col])], fontsize=9)
            if col == 0:
                ax.set_ylabel(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    set_chinese_font()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    train_loader, test_loader = build_loaders(args)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(param_groups(model, args.weight_decay), lr=args.blr, betas=(0.9, 0.95))
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"device {device}  params {n_param:.2f}M  train batches {len(train_loader)}")

    history = {"train": [], "test": []}
    for epoch in range(args.epochs):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch, args)
        test_loss = evaluate(model, test_loader, device, args.mask_ratio)
        history["train"].append(train_loss)
        history["test"].append(test_loss)
        print(
            f"epoch {epoch} done  train {train_loss:.4f}  test {test_loss:.4f}  "
            f"time {time.time() - start:.1f}s"
        )

    loss_path = os.path.join(args.output_dir, "loss.png")
    recon_path = os.path.join(args.output_dir, "recon.png")
    ckpt_path = os.path.join(args.output_dir, "checkpoint.pth")
    save_loss_plot(history, loss_path)
    save_recon_plot(model, test_loader, device, args.mask_ratio, recon_path, args.show)
    torch.save(
        {"model": model.state_dict(), "history": history, "args": vars(args)},
        ckpt_path,
    )
    print(f"saved {loss_path}")
    print(f"saved {recon_path}")
    print(f"saved {ckpt_path}")


if __name__ == "__main__":
    main()
