# FashionMnist VQ experiment with various settings.
# From https://github.com/minyoungg/vqtorch/blob/main/examples/autoencoder.py

from tqdm.auto import trange
from math import log2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.utils import save_image, make_grid
import os
from vector_quantize_pytorch import Sequential
from vector_quantize_pytorch import IBQ


lr = 3e-4
train_iter = 1000
seed = 1234
codebook_size = 2 ** 8
dim = 256
entropy_loss_weight = 0.1

device = "cuda" if torch.cuda.is_available() else "cpu"

def save_reconstruction_samples(model, data_loader, device, save_dir="samples", num_samples=8):
    model.eval()
    os.makedirs(save_dir, exist_ok=True)
    with torch.no_grad():
        x, _ = next(iter(data_loader))
        x = x[:num_samples].to(device)
        
        reconstructed, _, _ = model(x)
        reconstructed = reconstructed.clamp(-1., 1.)
        
        x_save = (x + 1) / 2
        reconstructed_save = (reconstructed + 1) / 2
        
        save_image(x_save, os.path.join(save_dir, 'original.png'), nrow=4, padding=2)
        save_image(reconstructed_save, os.path.join(save_dir, 'reconstructed.png'), nrow=4, padding=2)

        mse_loss = F.mse_loss(reconstructed, x).item()
        l1_loss = F.l1_loss(reconstructed, x).item()
        
    model.train()

def IBQAutoEncoder(
    codebook_size,
    dim,
    **vq_kwargs
):
    return Sequential(
        nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.GELU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
        nn.MaxPool2d(kernel_size=2, stride=2),
        # In general norm layers are commonly used in Resnet-based encoder/decoders
        # explicitly add one here with affine=False to avoid introducing new parameters
        nn.GroupNorm(4, 32, affine=False),
        nn.Conv2d(32, dim, kernel_size=1),
        IBQ(codebook_size=codebook_size, dim=dim, **vq_kwargs),
        nn.Conv2d(dim, 32, kernel_size=3, stride=1, padding=1),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(32, 16, kernel_size=3, stride=1, padding=1),
        nn.GELU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),
    )

def train(model, train_loader, train_iterations=1000):
    def iterate_dataset(data_loader):
        data_iter = iter(data_loader)
        while True:
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(data_loader)
                x, y = next(data_iter)
            yield x.to(device), y.to(device)

    for _ in (pbar := trange(train_iterations)):
        opt.zero_grad()
        x, _ = next(iterate_dataset(train_loader))
        out, indices, entropy_aux_loss = model(x)
        out = out.clamp(-1., 1.)

        rec_loss = F.l1_loss(out, x)
        (rec_loss + entropy_aux_loss).backward()

        opt.step()
        pbar.set_description(
              f"rec loss: {rec_loss.item():.3f} | "
            + f"quant loss: {entropy_aux_loss.item():.3f} | "
            + f"active %: {indices.unique().numel() / codebook_size * 100:.3f}"
        )
        save_reconstruction_samples(model, train_loader, device)

transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
)

train_dataset = DataLoader(
    datasets.FashionMNIST(
        root="~/data/fashion_mnist", train=True, download=True, transform=transform
    ),
    batch_size=256,
    shuffle=True,
)

torch.random.manual_seed(seed)

model = IBQAutoEncoder(
    codebook_size = codebook_size,
    dim = dim,
    entropy_loss_weight = entropy_loss_weight,
).to(device)

opt = torch.optim.AdamW(model.parameters(), lr=lr)

train(model, train_dataset, train_iterations=train_iter)
