# ddpm_cifar.py
"""
Simple DDPM implementation (PyTorch)
保存：python ddpm_cifar.py
依赖：torch torchvision
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, datasets, utils

# ---------------------------
# Config / Hyperparameters
# ---------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
image_size = 32
channels = 3
batch_size = 128
num_epochs = 30            # 教学用，想更好效果请增大
lr = 2e-4
save_dir = "ddpm_checkpoints"
os.makedirs(save_dir, exist_ok=True)

# diffusion steps
timesteps = 1000  # T in DDPM (常用 1000)
beta_start = 1e-4
beta_end = 2e-2

# ---------------------------
# Beta / Alpha schedules
# ---------------------------
betas = torch.linspace(beta_start, beta_end, timesteps).to(device)  # linear schedule
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), alphas_cumprod[:-1]], dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

# utility to convert to device and index at t
def extract(a, t, x_shape):
    """
    Extract coefficients for a batch of indices t.
    a: tensor of shape [T]
    t: tensor of shape [batch]
    returns: shape [batch, 1, 1, 1] compatible with images
    """
    batch_size = t.shape[0]
    out = a.gather(-1, t).float().reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    return out

# ---------------------------
# Simple UNet-like model
# ---------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()
        if time_emb_dim is not None:
            self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        else:
            self.time_mlp = None
        if in_ch != out_ch:
            self.res_conv = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.res_conv = nn.Identity()

    def forward(self, x, t_emb=None):
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)
        if self.time_mlp is not None and t_emb is not None:
            time_out = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
            h = h + time_out
        h = self.conv2(h)
        h = self.norm2(h)
        return self.act(h + self.res_conv(x))

class SimpleUNet(nn.Module):
    def __init__(self, ch=64, ch_mult=(1,2,2,4), time_emb_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        # initial conv
        self.init_conv = nn.Conv2d(channels, ch, 3, padding=1)

        # down blocks
        self.downs = nn.ModuleList()
        in_ch = ch
        for mult in ch_mult:
            out_ch = ch * mult
            self.downs.append(nn.ModuleList([
                ResidualBlock(in_ch, out_ch, time_emb_dim),
                ResidualBlock(out_ch, out_ch, time_emb_dim),
                nn.AvgPool2d(2)
            ]))
            in_ch = out_ch

        # middle
        self.mid1 = ResidualBlock(in_ch, in_ch, time_emb_dim)
        self.mid2 = ResidualBlock(in_ch, in_ch, time_emb_dim)

        # up blocks
        self.ups = nn.ModuleList()
        for mult in reversed(ch_mult):
            out_ch = ch * mult
            self.ups.append(nn.ModuleList([
                nn.Upsample(scale_factor=2, mode='nearest'),
                ResidualBlock(in_ch + out_ch, out_ch, time_emb_dim),
                ResidualBlock(out_ch, out_ch, time_emb_dim),
            ]))
            in_ch = out_ch

        self.final = nn.Sequential(
            ResidualBlock(in_ch, in_ch, time_emb_dim),
            nn.Conv2d(in_ch, channels, 1)
        )

    def forward(self, x, t):
        # t is [B] int timesteps -> convert to scaled float then embed
        t = t.float().unsqueeze(-1) / float(timesteps)
        t_emb = self.time_mlp(t)

        x = self.init_conv(x)
        hs = [x]
        # down
        for block, block2, downsample in self.downs:
            x = block(x, t_emb)
            x = block2(x, t_emb)
            hs.append(x)
            x = downsample(x)

        x = self.mid1(x, t_emb)
        x = self.mid2(x, t_emb)

        # up
        for upsample, block1, block2 in self.ups:
            x = upsample(x)
            skip = hs.pop()
            x = torch.cat([x, skip], dim=1)
            x = block1(x, t_emb)
            x = block2(x, t_emb)

        return self.final(x)

# ---------------------------
# Forward process q(x_t | x_0)
# ---------------------------
def q_sample(x_start, t, noise=None):
    """
    x_start: [B,C,H,W]
    t: [B] timesteps (0..T-1)
    return x_t
    """
    if noise is None:
        noise = torch.randn_like(x_start)
    sqrt_alpha_cumprod_t = extract(sqrt_alphas_cumprod, t, x_start.shape)
    sqrt_one_minus_alpha_cumprod_t = extract(sqrt_one_minus_alphas_cumprod, t, x_start.shape)
    return sqrt_alpha_cumprod_t * x_start + sqrt_one_minus_alpha_cumprod_t * noise

# ---------------------------
# Loss (predict noise)
# ---------------------------
def p_losses(model, x_start, t):
    noise = torch.randn_like(x_start)
    x_noisy = q_sample(x_start=x_start, t=t, noise=noise)
    predicted_noise = model(x_noisy, t)
    return F.mse_loss(predicted_noise, noise)

# ---------------------------
# Sampling (ancestral sampling)
# ---------------------------
@torch.no_grad()
def p_sample_loop(model, shape):
    model.eval()
    b = shape[0]
    img = torch.randn(shape, device=device)
    for i in reversed(range(timesteps)):
        t = torch.full((b,), i, device=device, dtype=torch.long)
        predicted_noise = model(img, t)
        beta_t = extract(betas, t, img.shape)
        sqrt_one_minus_alpha_cumprod_t = extract(sqrt_one_minus_alphas_cumprod, t, img.shape)
        sqrt_recip_alpha_t = 1.0 / torch.sqrt(extract(alphas, t, img.shape))
        # predict x0
        x0_pred = sqrt_recip_alpha_t * (img - beta_t / sqrt_one_minus_alpha_cumprod_t * predicted_noise)
        if i > 0:
            posterior_var_t = extract(posterior_variance, t, img.shape)
            noise = torch.randn_like(img)
            img = x0_pred + torch.sqrt(posterior_var_t) * noise
        else:
            img = x0_pred
    model.train()
    return img

# ---------------------------
# Data loader (CIFAR-10)
# ---------------------------
transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),  # [0,1]
    transforms.Normalize([0.5]*channels, [0.5]*channels),  # [-1,1]
])
train_ds = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

# ---------------------------
# Instantiate model, optimizer
# ---------------------------
model = SimpleUNet(ch=64).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# ---------------------------
# Training loop
# ---------------------------
global_step = 0
for epoch in range(num_epochs):
    for batch_idx, (x, _) in enumerate(train_loader):
        x = x.to(device)  # normalized [-1,1]
        b = x.shape[0]
        t = torch.randint(0, timesteps, (b,), device=device).long()
        loss = p_losses(model, x, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        global_step += 1
        if global_step % 200 == 0:
            print(f"Epoch {epoch} step {global_step} loss {loss.item():.4f}")

        # 每若干步保存并生成样本
        if global_step % 2000 == 0:
            torch.save(model.state_dict(), os.path.join(save_dir, f"ddpm_epoch{epoch}_step{global_step}.pt"))
            samples = p_sample_loop(model, (64, channels, image_size, image_size))
            samples = (samples.clamp(-1,1) + 1) / 2.0  # to [0,1]
            utils.save_image(samples, os.path.join(save_dir, f"samples_{global_step}.png"), nrow=8)
            print(f"Saved samples and checkpoint at step {global_step}")

    # 每个 epoch 结束也保存
    torch.save(model.state_dict(), os.path.join(save_dir, f"ddpm_epoch{epoch}.pt"))
    print(f"Epoch {epoch} finished. Model saved.")

# 训练结束后做一次大规模采样
final_samples = p_sample_loop(model, (64, channels, image_size, image_size))
final_samples = (final_samples.clamp(-1,1) + 1) / 2.0
utils.save_image(final_samples, os.path.join(save_dir, f"final_samples.png"), nrow=8)
print("Training complete. Final samples saved.")
