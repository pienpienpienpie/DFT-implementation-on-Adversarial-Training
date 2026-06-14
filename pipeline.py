import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ============================================================
# 1. Improved Simple CNN 
# ============================================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# ============================================================
# 2. Standard PGD Attack
# ============================================================
def pgd_attack(
    model,
    images,
    labels,
    eps=0.3,
    alpha=0.01,
    iters=10
):
    model.eval()

    adv_images = images.clone().detach()
    adv_images = adv_images + torch.empty_like(adv_images).uniform_(-eps, eps)
    adv_images = torch.clamp(adv_images, 0, 1)

    for _ in range(iters):
        adv_images.requires_grad = True
        outputs = model(adv_images)

        loss = F.cross_entropy(outputs, labels)

        grad = torch.autograd.grad(
            loss,
            adv_images,
            retain_graph=False,
            create_graph=False
        )[0]

        adv_images = adv_images.detach() + alpha * grad.sign()

        delta = torch.clamp(
            adv_images - images,
            min=-eps,
            max=eps
        )

        adv_images = torch.clamp(
            images + delta,
            0,
            1
        ).detach()

    return adv_images


# ============================================================
# 3. High Frequency Energy Extraction
# ============================================================
def extract_high_frequency_energy(
    x_clean,
    x_adv,
    radius=6
):
    fft_clean = torch.fft.fftshift(
        torch.fft.fft2(x_clean),
        dim=(-2, -1)
    )

    fft_adv = torch.fft.fftshift(
        torch.fft.fft2(x_adv),
        dim=(-2, -1)
    )

    diff = torch.abs(fft_adv - fft_clean)

    B, C, H, W = diff.shape

    yy, xx = torch.meshgrid(
        torch.arange(H, device=x_clean.device),
        torch.arange(W, device=x_clean.device),
        indexing='ij'
    )

    center_y = H // 2
    center_x = W // 2

    dist = torch.sqrt(
        (yy - center_y) ** 2 +
        (xx - center_x) ** 2
    )

    high_pass_mask = (dist > radius).float()
    high_pass_mask = high_pass_mask.unsqueeze(0).unsqueeze(0)

    hf_diff = diff * high_pass_mask
    hf_energy = hf_diff.mean(dim=(1, 2, 3))

    return hf_energy


# ============================================================
# 4. Frequency Adaptive Loss (Z-score 제거 및 다이얼 최적화)
# ============================================================
class FrequencyAdaptiveLoss(nn.Module):
    def __init__(
        self,
        threshold=0.08,
        scale=0.03,
        radius=6
    ):
        super().__init__()

        self.ce = nn.CrossEntropyLoss(reduction='mean')
        self.threshold = threshold
        self.scale = scale
        self.radius = radius

    def forward(
        self,
        x_clean,
        x_adv,
        logits_clean,
        logits_adv,
        targets
    ):
        hf_energy = extract_high_frequency_energy(
            x_clean,
            x_adv,
            self.radius
        )

        alpha = torch.sigmoid(
            (hf_energy - self.threshold) / self.scale
        )

        alpha = alpha.view(-1, 1).detach()

        loss_clean = self.ce(logits_clean, targets).view(-1, 1)
        loss_adv = self.ce(logits_adv, targets).view(-1, 1)

        total_loss = (1 - 0.5*alpha) * loss_clean + 0.5*alpha * loss_adv

        return (
            total_loss.mean(),
            alpha.mean().item(),
            alpha.std().item()
        )


# ============================================================
# 5. Main
# ============================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    batch_size = 128
    epochs = 15

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = SimpleCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    criterion = FrequencyAdaptiveLoss(
    threshold=0.08,
    scale=0.03,
    radius=6
)

    print("Training Start")

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            images_adv = pgd_attack(
                model,
                images,
                targets,
                eps=0.3,
                alpha=0.06,
                iters=10
            )

            model.train()
            optimizer.zero_grad()

            logits_clean = model(images)
            logits_adv = model(images_adv)

            loss, alpha_mean, alpha_std = criterion(
                images,
                images_adv,
                logits_clean,
                logits_adv,
                targets
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss={running_loss/len(train_loader):.4f} "
            f"AlphaMean={alpha_mean:.3f} "
            f"AlphaStd={alpha_std:.3f}"
        )

    print("\nEvaluation Start")
    model.eval()

    clean_correct = 0
    robust_correct = 0
    total = 0

    for images, targets in test_loader:
        images = images.to(device)
        targets = targets.to(device)
        total += targets.size(0)

        with torch.enable_grad():
            images_adv = pgd_attack(
                model,
                images,
                targets,
                eps=0.3,
                alpha=0.01,
                iters=20
            )

        with torch.no_grad():
            outputs_clean = model(images)
            outputs_adv = model(images_adv)

        pred_clean = outputs_clean.argmax(1)
        pred_adv = outputs_adv.argmax(1)

        clean_correct += (pred_clean == targets).sum().item()
        robust_correct += (pred_adv == targets).sum().item()

    clean_acc = (clean_correct / total) * 100
    robust_acc = (robust_correct / total) * 100

    print("\n========================")
    print(f"Clean Accuracy : {clean_acc:.2f}%")
    print(f"Robust Accuracy: {robust_acc:.2f}%")
    print("========================")


if __name__ == "__main__":
    main()
