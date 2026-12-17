from pathlib import Path

import torch
import torchvision
from diffusers import DDPMScheduler, UNet2DModel
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from torchvision.io import decode_image
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"
tensor_size = (128, 128)
BASE_DIR = Path.cwd()
DATA_PATH = BASE_DIR / "data"
IMAGES_DIR = DATA_PATH / "pokemon"


class ImageDataset(Dataset):
    def __init__(self, images, transform=None, target_transform=None):
        self.images = images
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = decode_image(self.images[idx])
        if self.transform:
            image = self.transform(image)
        return image


def main():
    images = list(IMAGES_DIR.iterdir())

    transform = transforms.Compose([
        transforms.Resize(tensor_size),
        transforms.ConvertImageDtype(torch.float32),
    ])

    dataset = ImageDataset(images, transform=transform)
    dataset_length = len(dataset)
    train_size = int(0.8 * dataset_length)
    test_size = dataset_length - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=8, shuffle=True)

    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
    net = UNet2DModel(
        sample_size=tensor_size[0], in_channels=3, out_channels=3,
        layers_per_block=2, block_out_channels=(64, 128, 128),
        down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D", "UpBlock2D"),
    )

    n_epochs = 50
    net.to(device)
    loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    losses = []

    for epoch in range(n_epochs):
        print(f"EPOCH {epoch + 1}")
        net.train()
        for x in tqdm(train_dataloader):
            x = x.to(device) * 2 - 1
            noise = torch.randn_like(x)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                      (x.shape[0],), device=device).long()
            noisy_x = noise_scheduler.add_noise(x, noise, timesteps)

            pred = net(noisy_x, timesteps).sample
            loss = loss_fn(pred, noise)

            opt.zero_grad()
            loss.backward()
            opt.step()

            losses.append(loss.item())

        avg_loss = sum(losses[-len(train_dataloader):])/len(train_dataloader)
        print(f'Finished epoch {epoch}. Average loss for this epoch: {avg_loss:05f}')

    outputs = Path("outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    n_steps = 500
    net.eval()
    noise_scheduler.set_timesteps(n_steps, device=device)

    with torch.no_grad():
        for index in range(1, 4):
            x = torch.randn(1, 3, *tensor_size, device=device)
            for t in tqdm(noise_scheduler.timesteps):
                predicted_noise = net(x, t).sample
                x = noise_scheduler.step(predicted_noise, t, x).prev_sample

            image = ((x[0].cpu() + 1) / 2).clamp(0, 1)
            torchvision.utils.save_image(image, outputs / f"pokemon_{index}.png")

    (outputs / "report.md").write_text(
        Path("lab4_report_template.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
