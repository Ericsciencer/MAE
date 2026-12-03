"""MAE，和论文默认结构对齐的单文件版本。

He et al., Masked Autoencoders Are Scalable Vision Learners, CVPR 2022.

数据流（224 的图、16x16 patch、遮住 75%）：

    图像 [B, 3, 224, 224]
      -> 196 个 patch，加上固定的 sin-cos 位置编码
      -> 随机丢掉 147 个，编码器只看到剩下的 49 个，再加 1 个 class token
      -> 解码器把共享的 mask token 填回被丢掉的位置，序列长度变回 1 + 196
      -> 线性层预测每个 patch 的像素，MSE 只算被遮住的那些
"""

import math

import torch
import torch.nn as nn


# ============================================================
# 1. PatchEmbed + 正弦余弦位置编码
# ============================================================
class PatchEmbed(nn.Module):
    """用步长等于核大小的卷积，把图像切成不重叠的 patch 并线性投影。"""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: [B, 3, H, W] -> [B, D, H/P, W/P] -> [B, L, D]
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


def get_1d_sincos_pos_embed(embed_dim, pos):
    """pos: [M] 或可被拉成 [M] 的坐标，返回 [M, embed_dim]。"""
    omega = torch.arange(embed_dim // 2, dtype=torch.float64)
    omega = omega / (embed_dim / 2.0)
    omega = 1.0 / (10000.0 ** omega)
    pos = pos.reshape(-1).to(dtype=torch.float64)
    out = pos[:, None] * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """每个 patch 一个位置向量。前一半通道编码横坐标，后一半编码纵坐标。

    cls_token=True 时在最前面加一行 0，对应 class token 的位置。
    返回 [grid*grid, dim]，或带 class token 时 [1 + grid*grid, dim]。
    """
    grid_h = torch.arange(grid_size, dtype=torch.float64)
    grid_w = torch.arange(grid_size, dtype=torch.float64)
    # indexing='xy'：第一个网格沿宽度变化，和官方 MAE 的 np.meshgrid(w, h) 一致。
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="xy")
    emb_w = get_1d_sincos_pos_embed(embed_dim // 2, grid_w)
    emb_h = get_1d_sincos_pos_embed(embed_dim // 2, grid_h)
    emb = torch.cat([emb_w, emb_h], dim=1)
    if cls_token:
        emb = torch.cat([torch.zeros(1, embed_dim, dtype=emb.dtype), emb], dim=0)
    return emb


# ============================================================
# 2. 随机掩码：每个样本打乱后丢掉后面的 patch
# ============================================================
def random_masking(x, mask_ratio):
    """x: [B, L, D]，已经加过位置编码。

    返回:
        x_keep:      [B, len_keep, D]  保留下来的 patch，顺序是打乱后的
        mask:        [B, L]            1 = 被遮住，0 = 保留，顺序是原来的图像顺序
        ids_restore: [B, L]            把打乱后的序列还原成图像顺序的下标
    """
    batch, length, dim = x.shape
    len_keep = int(length * (1 - mask_ratio))

    noise = torch.rand(batch, length, device=x.device)
    ids_shuffle = torch.argsort(noise, dim=1)          # 噪声小的排前面，这些位置被保留
    ids_restore = torch.argsort(ids_shuffle, dim=1)    # 逆置换

    ids_keep = ids_shuffle[:, :len_keep]
    x_keep = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, dim))

    mask = torch.ones(batch, length, device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return x_keep, mask, ids_restore


# ============================================================
# 3. 标准 Pre-Norm Transformer Block
#    多头注意力和官方的 QKV 线性层是同一个计算，这里用 PyTorch 自带实现。
# ============================================================
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads, bias=qkv_bias, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


# ============================================================
# 4. MAE
# ============================================================
class MaskedAutoencoder(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        mlp_ratio=4.0,
        norm_pix_loss=True,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.norm_pix_loss = norm_pix_loss

        # ---------- 编码器：ViT，只吃可见 patch ----------
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        # 辅助 class token。重建用不到它，留着是为了和后面的 ViT 分类头对齐。
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 位置编码固定，不训练。长度是 1 个 class token + 全部 patch。
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)

        self.blocks = nn.ModuleList(
            [Block(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        # ---------- 解码器：更窄、更浅，吃完整序列 ----------
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False
        )
        self.decoder_blocks = nn.ModuleList(
            [Block(decoder_embed_dim, decoder_num_heads, mlp_ratio) for _ in range(decoder_depth)]
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        # 每个 token 预测一个 patch 里的全部像素
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * in_chans, bias=True)

        self.initialize_weights()

    def initialize_weights(self):
        grid = self.patch_embed.grid_size
        pos = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid, cls_token=True)
        self.pos_embed.data.copy_(pos.float().unsqueeze(0))
        dec_pos = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], grid, cls_token=True)
        self.decoder_pos_embed.data.copy_(dec_pos.float().unsqueeze(0))

        # patch 投影是卷积，按线性层的方式做 Xavier，和 ViT / MAE 一致。
        weight = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(weight.view(weight.shape[0], -1))
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def patchify(self, imgs):
        """[B, 3, H, W] -> [B, L, P*P*3]，像素排列和 patch embed 的行优先顺序一致。"""
        p = self.patch_size
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum("nchpwq->nhwpqc", x)
        return x.reshape(imgs.shape[0], h * w, p * p * 3)

    def unpatchify(self, x):
        """[B, L, P*P*3] -> [B, 3, H, W]。"""
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(x.shape[0], h, w, p, p, 3)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], 3, h * p, w * p)

    def forward_encoder(self, imgs, mask_ratio):
        x = self.patch_embed(imgs)                  # [B, L, D]
        x = x + self.pos_embed[:, 1:, :]            # 先加上 patch 的位置，再遮挡

        x, mask, ids_restore = random_masking(x, mask_ratio)  # [B, len_keep, D]

        # class token 用位置编码的第 0 行（全 0）
        cls = self.cls_token + self.pos_embed[:, :1, :]
        x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)  # [B, 1+len_keep, D]

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        # x: [B, 1+len_keep, encoder_dim]
        x = self.decoder_embed(x)                   # [B, 1+len_keep, decoder_dim]

        # mask token 的个数 = 被丢掉的 patch 数。class token 不占这个名额。
        num_mask = ids_restore.shape[1] + 1 - x.shape[1]
        mask_tokens = self.mask_token.expand(x.shape[0], num_mask, -1)
        # 打乱顺序下拼成完整 patch 序列：前面是可见 patch，后面是 mask token
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(
            x_, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, x_.shape[-1])
        )                                           # 还原成图像从左到右、从上到下的顺序
        x = torch.cat([x[:, :1, :], x_], dim=1)     # [B, 1+L, decoder_dim]

        # mask token 只有在这里才知道自己在图像的哪个位置
        x = x + self.decoder_pos_embed

        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        x = x[:, 1:, :]                             # 丢掉 class token，[B, L, P*P*3]
        return x

    def forward_loss(self, imgs, pred, mask):
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6) ** 0.5

        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)                    # 每个 patch 一个标量，[B, L]
        loss = (loss * mask).sum() / mask.sum()     # 只平均被遮住的 patch
        return loss

    def forward(self, imgs, mask_ratio=0.75):
        latent, mask, ids_restore = self.forward_encoder(imgs, mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask


# ============================================================
# 5. 优化器分组
#    论文：AdamW，beta=(0.9, 0.95)，weight decay 0.05。
#    1 维参数（LayerNorm、bias）不做衰减。位置编码 requires_grad=False，不进优化器。
#    绝对学习率 = 1.5e-4 * batch_size / 256，再加 40 epoch warmup 和 cosine。
# ============================================================
def param_groups(model, weight_decay=0.05):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def cosine_lr(optimizer, epoch, epochs, warmup_epochs, base_lr, batch_size, min_lr=0.0):
    """epoch 可以是小数（epoch + step / steps_per_epoch），这样每个 iteration 都在调学习率。"""
    lr = base_lr * batch_size / 256
    if epoch < warmup_epochs:
        lr = lr * epoch / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        lr = min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MaskedAutoencoder(
        img_size=224,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        norm_pix_loss=True,
    ).to(device)

    shapes = {}
    model.blocks[0].register_forward_hook(lambda _m, inp, _o: shapes.__setitem__("encoder", tuple(inp[0].shape)))
    model.decoder_blocks[0].register_forward_hook(
        lambda _m, inp, _o: shapes.__setitem__("decoder", tuple(inp[0].shape))
    )

    imgs = torch.randn(2, 3, 224, 224, device=device)
    loss, pred, mask = model(imgs, mask_ratio=0.75)
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"device            {device}")
    print(f"params            {num_params:.1f} M")
    print(f"encoder input     {shapes['encoder']}   # [B, 1+49, 768]，class token + 可见 patch")
    print(f"decoder input     {shapes['decoder']}  # [B, 1+196, 512]，补回全部 patch")
    print(f"pred              {tuple(pred.shape)}  # [B, 196, 16*16*3]")
    print(f"masked patches    {int(mask[0].sum())} / {mask.shape[1]}")
    print(f"loss              {loss.item():.4f}")
