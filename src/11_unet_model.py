
import torch
import torch.nn as nn

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layers(x)

class UNet(nn.Module):

    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(in_channels, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Decoder
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.dec1 = DoubleConv(64, 32)

        # Pixel-level prediction
        self.output = nn.Conv2d(32, out_channels, 1)

    def forward(self, x):

        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        # Bottleneck
        b = self.bottleneck(self.pool(e3))

        # Decoder with skip connections
        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.output(d1)

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("UNET ARCHITECTURE TEST")
    print("=" * 50)
    print("PyTorch version:", torch.__version__)
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("CUDA is not available.")

    model = UNet(
        in_channels=12,
        out_channels=1
    ).to(device)

    model.eval()

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_parameters)

    # Synthetic input for architecture verification
    sample_input = torch.randn(
        1, 12, 64, 64,
        device=device
    )

    with torch.no_grad():
        logits = model(sample_input)
        probabilities = torch.sigmoid(logits)

    print("\nInput shape:", tuple(sample_input.shape))
    print("Output shape:", tuple(logits.shape))

    print(
        "Probability range:",
        float(probabilities.min()),
        float(probabilities.max())
    )

    assert logits.shape == (1, 1, 64, 64)
    assert torch.isfinite(logits).all()

    print("\nUNet forward pass: PASSED")
    print("Architecture test completed.")

if __name__ == "__main__":
    main()