# Masked Autoencoder (MAE) | 掩码自编码器

### 选择语言 | Language

[中文简介](#简介) | [English](#introduction)

### 结果 | Result

在 CIFAR-10 上训练 50 个 epoch 后，遮挡 patch 的归一化像素 MSE：训练集 **0.527**，测试集 **0.526**。

训练损失曲线：

<img width="900" height="600" alt="image" src="https://github.com/user-attachments/assets/fbeaf65b-adda-4295-ba38-b236269ab255" />


75% 随机遮挡下的重建效果（上：原图，中：编码器实际看见的 patch，下：可见 patch 贴回原图、被遮住的 patch 用解码器预测）：

<img width="1920" height="780" alt="image" src="https://github.com/user-attachments/assets/9d01385f-88e8-43eb-bf40-77f8e1ed94e4" />


---

## 简介

掩码自编码器（Masked Autoencoder，简称 MAE）由 **Kaiming He、Xinlei Chen、Saining Xie、Yanghao Li、Piotr Dollár 和 Ross Girshick** 于 2021 年提出（CVPR 2022）。它的核心贡献是**把自然语言里 BERT 的掩码预测搬到视觉上，并用一套非对称的编码器–解码器，让 Vision Transformer 能够在极高遮挡比例下做自监督预训练**。图像不像句子那样信息稀疏：相邻像素高度冗余，把一小块涂掉，模型靠局部纹理就能补上，学不到语义。MAE 因此默认遮住 **75%** 的 patch，迫使编码器从少量可见块里推断物体的整体结构。

在 MAE 之前，视觉自监督要么依赖对比学习（需要大 batch、强数据增强和双视图），要么沿用 BERT 式的掩码建模，却把 mask token 一并送进沉重的编码器。MAE 把这两件事拆开：编码器只处理保留下来的 patch，mask token 推迟到一个更窄、更浅的解码器里才出现。这种不对称设计让编码器的计算量大致随可见 patch 的比例下降。

本复现基于 PyTorch，写在两个文件里。`jiagou.py` 是模型：切块、固定的正弦–余弦位置编码、随机遮挡、只看可见 patch 的编码器、补上 mask token 的解码器，以及只在被遮住 patch 上计算的均方误差。`train_cifar.py` 用这个模型在 **CIFAR-10** 上训练，并写出损失曲线和重建图。指标是**被遮住 patch 的归一化像素 MSE**。

## 架构

结构在 `jiagou.py` 的 `MaskedAutoencoder` 里，和论文默认的 ViT-B/16 对齐。以文件开头的数据流为例：224×224 的图、16×16 的 patch、遮挡 75%，一张图变成 196 个 patch，编码器只看见其中 49 个，外加 1 个 class token。

- **切块（PatchEmbed）**：用步长等于核大小的卷积，把图像切成不重叠的 patch，并线性投影到嵌入维度。位置编码是固定的二维正弦–余弦向量，`requires_grad=False`；横纵坐标各占一半通道。位置编码在遮挡之前加上，这样每个可见 patch 知道自己在图像中的位置。
- **随机遮挡（`random_masking`）**：对每个样本独立采样均匀噪声，按噪声排序后丢掉尾部的 patch。返回三样东西：保留的 token、原图顺序下的 0/1 遮挡表（1 表示被遮住），以及把打乱顺序还原成图像顺序的下标 `ids_restore`。
- **编码器**：Pre-Norm Transformer，只吃可见 patch 加一个辅助 class token。序列里没有 mask token。注意力用 PyTorch 的 `MultiheadAttention`，MLP 是 Linear–GELU–Linear。论文默认宽度 768、12 层、12 头。class token 不参与像素损失，留在序列里是为了和分类用的 ViT 对齐。
- **解码器**：一层线性把编码器输出投影到更窄的宽度（默认 512），再把一份共享的、可学习的 mask token 填进所有被丢掉的位置，按 `ids_restore` 排回从左到右、从上到下的顺序，然后加上解码器自己的正弦–余弦位置编码。mask token 直到这一步才知道自己该补哪一块。解码器默认 8 层、16 头。
- **预测与损失**：最后的线性层为每个 patch 预测全部像素（默认 16×16×3）。损失是均方误差，**只平均被遮住的 patch**。`norm_pix_loss=True` 时，每个 patch 先减自身均值、再除以标准差，模型拟合的是局部对比度，而不是整张图的亮度。

```text
图像 [B, 3, 224, 224]
  -> 196 个 patch + 固定 sin-cos 位置编码
  -> 随机丢掉 147 个；编码器只看剩下的 49 个，再加 1 个 class token
  -> 解码器把共享 mask token 填回被丢掉的位置，序列长度回到 1 + 196
  -> 线性层预测每个 patch 的像素；MSE 只算被遮住的 patch
```

<img width="1489" height="845" alt="image" src="https://github.com/user-attachments/assets/00ae70f6-8c52-458c-97ae-b330d3052299" />


直接运行 `python jiagou.py` 会在随机的 224×224 输入上走一遍上述形状，并打印参数量、编码器输入 `[B, 1+49, 768]`、解码器输入 `[B, 1+196, 512]` 和预测 `[B, 196, 16×16×3]`。优化器分组也在这个文件里：AdamW，β 为 `(0.9, 0.95)`，权重衰减 0.05；一维参数（LayerNorm、bias）不衰减。绝对学习率是 `1.5e-4 * batch_size / 256`，线性 warmup 之后余弦下降，由 `cosine_lr` 按 iteration 更新。

**注意**：README 里的曲线和重建图不是上面这组 224 的默认宽度，而是 `train_cifar.py` 里缩小后的配置。CIFAR-10 是 32×32，patch 取 4×4，得到 8×8 = 64 个 patch，75% 遮挡后编码器只看 16 个。编码器宽度 192、6 层、3 头，解码器宽度 128、4 层、4 头，合计约 **3.5M** 参数。遮挡方式、损失只算被遮住的 patch、按 patch 归一化像素，以及 AdamW 和余弦学习率，与 `jiagou.py` 里的论文设置相同。

更多细节可以见文章：MAE深入浅出

## 数据集

`train_cifar.py` 使用 **CIFAR-10**。

- **任务类型**：自监督重建。随机遮住 75% 的 patch，用解码器把像素补回来。本脚本只记录重建损失，并画出原图、遮挡图和重建图。
- **数据规模**：训练集 50000 张，测试集 10000 张。图像为 32×32、三通道，10 个类别：airplane、automobile、bird、cat、deer、dog、frog、horse、ship、truck。
- **预处理**：训练集做随机水平翻转、`ToTensor()`，再用均值 `(0.4914, 0.4822, 0.4465)` 和标准差 `(0.2470, 0.2435, 0.2616)` 归一化。不做颜色抖动，也不做随机裁剪，因为图已经是网络的输入尺寸。测试集只做归一化。数据从 `./data` 里已解压的 CIFAR-10 读取。
- **评估指标**：被遮住 patch 上的均方误差。像素目标是每个 patch 减均值、除标准差之后的值，因此不能和「原始 0–1 像素上的 MSE」直接对比。越低表示被遮住的区域补得越接近原图的局部结构。训练和测试每次前向都会重新采样遮挡，两条曲线会一起抖动。

| 遮挡 patch 的 MSE | 在本配置（CIFAR-10，3.5M，75% 遮挡）上的现象 |
| --- | --- |
| > 0.9 | 训练刚开始。重建接近糊成一块的颜色，物体轮廓还看不出来 |
| 0.7 ~ 0.9 | 前几个 epoch。大块颜色和大致布局开始出现 |
| 0.55 ~ 0.7 | 类别轮廓可辨，边缘和纹理仍然被抹平 |
| ≈ 0.53 | 本实验 50 个 epoch 后的收敛区间。形状、颜色和布局可辨认；75% 的格子本来就没有给模型看，细节依然偏糊 |

数据集主页：[https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)

## 复现

依赖是这两个文件实际 import 的包：`torch`、`torchvision`、`matplotlib`。

```bash
python jiagou.py
python train_cifar.py --epochs 50 --batch-size 128
```

第一条只检查 `jiagou.py` 在论文默认尺寸上的张量形状。第二条在 CIFAR-10 上训练，损失曲线、重建图和权重写到 `./output_cifar/`。上面的结果对应第二条：batch 128、基础学习率 `1.5e-4`（绝对学习率 `1.5e-4 * 128 / 256 = 7.5e-5`）、warmup 2 个 epoch、遮挡比例 0.75、`norm_pix_loss=True`。默认 `--epochs` 是 10；`--subset` 可以只取训练集前若干张做短跑。

---

## Introduction

The Masked Autoencoder (MAE), introduced by **Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, and Ross Girshick** in 2021 (CVPR 2022), brings BERT-style masked prediction to vision. Its core design is an **asymmetric encoder–decoder that trains a Vision Transformer by self-supervision under a very high masking ratio**. Images are spatially redundant: hide a small patch and a model can inpaint it from local texture without learning semantics. MAE therefore masks **75%** of the patches by default, so the encoder has to infer object structure from what little remains.

Earlier visual self-supervised learning either used contrastive objectives, which want large batches, heavy augmentation, and two views, or followed BERT and fed mask tokens through the heavy encoder. MAE splits the two roles. The encoder processes only the visible patches. Mask tokens appear later, inside a narrower and shallower decoder. Encoder compute then scales with the fraction of patches that are kept.

This reproduction is two files. `jiagou.py` is the model: patch embedding, fixed sine–cosine positions, random masking, an encoder that sees only visible patches, a decoder that inserts mask tokens, and mean squared error on removed patches only. `train_cifar.py` trains that model on **CIFAR-10** and writes the loss curve and reconstruction figure. The metric is **masked-patch MSE in per-patch normalized pixel space**.

## Architecture

The network is `MaskedAutoencoder` in `jiagou.py`, aligned with the paper's default ViT-B/16. The data flow at the top of that file is the reference: a 224×224 image, patch size 16, 75% masking, 196 patches, of which the encoder sees 49 plus one class token.

- **PatchEmbed.** A convolution whose stride equals its kernel size splits the image into non-overlapping patches and projects them linearly. Positional embeddings are fixed 2D sine–cosine vectors with `requires_grad=False`; width and height each occupy half of the channels. They are added before masking, so every visible patch knows where it sits.
- **`random_masking`.** Each sample draws independent uniform noise and drops the patches that sort to the end. It returns the kept tokens, a binary mask in the original patch order (1 means removed), and `ids_restore`, the indices that unshuffle the sequence.
- **Encoder.** A pre-norm Transformer over the visible patches and one auxiliary class token. There are no mask tokens in this sequence. Attention is `MultiheadAttention`; the MLP is Linear–GELU–Linear. The paper default is width 768, depth 12, 12 heads. The class token is not used in the pixel loss; it stays in the sequence so the encoder matches a classification ViT.
- **Decoder.** A linear layer projects encoder tokens to a narrower width (512 by default). One shared learned mask token is inserted at every removed position, the sequence is unshuffled with `ids_restore`, and the decoder's own sine–cosine positional embeddings are added. Only here does a mask token learn which patch it stands for. The default decoder has 8 blocks and 16 heads.
- **Prediction and loss.** A linear head predicts every pixel of every patch (16×16×3 by default). The loss is mean squared error **averaged only over removed patches**. With `norm_pix_loss=True`, each target patch is centered and scaled by its own mean and standard deviation, so the model fits local contrast rather than overall brightness.

```text
image [B, 3, 224, 224]
  -> 196 patches + fixed sine-cosine positions
  -> drop 147 at random; the encoder sees the other 49, plus 1 class token
  -> the decoder fills the dropped positions with a shared mask token (length 1 + 196)
  -> a linear layer predicts pixels; MSE is computed only on removed patches
```

`python jiagou.py` runs this path on random 224×224 inputs and prints the parameter count, encoder input `[B, 1+49, 768]`, decoder input `[B, 1+196, 512]`, and prediction `[B, 196, 16×16×3]`. Optimizer grouping is in the same file: AdamW with betas `(0.9, 0.95)` and weight decay 0.05; 1-D parameters (LayerNorm, bias) are not decayed. The absolute learning rate is `1.5e-4 * batch_size / 256`. `cosine_lr` applies linear warmup and then cosine decay, updated every iteration.

**Note.** The curve and reconstructions in this README use the smaller network constructed in `train_cifar.py`, not the 224-pixel defaults above. CIFAR-10 images are 32×32, the patch size is 4, and there are 64 patches, of which the encoder sees 16. The encoder is width 192, depth 6, 3 heads; the decoder is width 128, depth 4, 4 heads; about **3.5M** parameters in total. Masking, the masked-patch loss, per-patch normalized pixels, AdamW, and cosine decay are the same settings as in `jiagou.py`.

## Dataset

`train_cifar.py` uses **CIFAR-10**.

- **Task.** Self-supervised reconstruction. 75% of the patches are masked at random and the decoder predicts pixels. The script records reconstruction loss and draws the original, the masked view, and the reconstruction.
- **Scale.** 50,000 training images and 10,000 test images, 32×32 RGB, 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
- **Preprocessing.** Random horizontal flip, `ToTensor()`, then normalization with mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2470, 0.2435, 0.2616)`. No color jitter and no random crop: the images are already the network input size. The test set is only normalized. Files are read from the extracted CIFAR-10 archive under `./data`.
- **Metric.** Mean squared error on masked patches. Targets are per-patch standardized, so the number is not comparable to MSE on raw pixels in `[0, 1]`. Lower is a closer match to the held-out local structure. Train and test each draw a fresh random mask, so the two curves move together.

| Masked-patch MSE | What it looks like in this setup (CIFAR-10, 3.5M, 75% mask) |
| --- | --- |
| > 0.9 | Start of training. Reconstructions are nearly flat color; object outlines are not visible |
| 0.7 ~ 0.9 | First few epochs. Large color regions and a rough layout appear |
| 0.55 ~ 0.7 | Class silhouettes are recognizable; edges and texture are still smoothed away |
| ≈ 0.53 | Where this 50-epoch run settles. Shape, color, and layout are recognizable. Three quarters of the patches were never shown, so fine detail stays soft |

Dataset page: [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)

## Reproduction

The imports used by these two files are `torch`, `torchvision`, and `matplotlib`.

```bash
python jiagou.py
python train_cifar.py --epochs 50 --batch-size 128
```

The first command only checks tensor shapes in `jiagou.py` at the paper's default size. The second trains on CIFAR-10 and writes the loss curve, reconstruction figure, and checkpoint to `./output_cifar/`. The figures above come from that command: batch 128, base learning rate `1.5e-4` (absolute lr `1.5e-4 * 128 / 256 = 7.5e-5`), 2 warmup epochs, mask ratio `0.75`, and `norm_pix_loss=True`. The default `--epochs` is 10. `--subset` trains on only the first N training images.

---

## 原文章 | Original article

He K, Chen X, Xie S, Li Y, Dollár P, Girshick R. Masked Autoencoders Are Scalable Vision Learners[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2022.

arXiv: [https://arxiv.org/abs/2111.06377](https://arxiv.org/abs/2111.06377)
