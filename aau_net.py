"""
AAU-Net: An Adaptive Attention U-Net for Ultrasound Image Segmentation
======================================================================
Επίσημη αρχιτεκτονική από το άρθρο (IEEE Transactions on Medical Imaging, 2023):
  Chen et al., "AAU-net: An Adaptive Attention U-net for Breast Lesions Segmentation
  in Ultrasound Images", IEEE TMI, vol. 42, no. 5, pp. 1289-1300, 2023.
  Official GitHub: https://github.com/CGPxy/AAU-net (HAAM.py & AAU-net.py)

Βασικά Χαρακτηριστικά:
  - Αντικαθιστά τις κλασικές συνελίξεις του U-Net με το Hybrid Adaptive Attention Module (HAAM).
  - Κάθε HAAM αποτελείται από:
      (a) Channel Self-Attention Block: Παράλληλη εξαγωγή χαρακτηριστικών με 3x3 Dilated Conv (rate=3)
          και 5x5 Conv, Global Average Pooling, FC layers και δυναμική στάθμιση καναλιών (α και 1-α).
      (b) Spatial Self-Attention Block: Εξαγωγή χωρικών χαρακτηριστικών (3x3 Conv -> 1x1 Conv) και
          αυτο-προσαρμοζόμενη χωρική σύντηξη (β και 1-β) με την έξοδο του Channel Attention Block.
  - Κανάλια των 5 επιπέδων (όπως στο Figure 1 του paper): [32, 64, 128, 256, 512], με 2 διαδοχικά
    HAAM blocks ανά επίπεδο στον Encoder και στον Decoder.
  - Προσαρμοσμένο για 1 κανάλι εισόδου (Ultrasound 256x256) και n_classes=4 (Background, Brain, CSP, LV).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _SafeBatchNorm2d(nn.BatchNorm2d):
    """
    BatchNorm2d ασφαλές για τανυστές (1, C, 1, 1) μετά από Global Average Pooling,
    όταν το τελευταίο batch μιας εποχής έχει μέγεθος 1 (B=1, H=1, W=1).
    Διατηρεί 100% ίδια τα κλειδιά του state_dict με το standard nn.BatchNorm2d.
    """
    def forward(self, x):
        if self.training and x.numel() == x.size(1):
            return F.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, momentum=0.0, eps=self.eps
            )
        return super().forward(x)


class ChannelSelfAttentionBlock(nn.Module):
    """
    (a) Channel Self-Attention Block του HAAM (από το επίσημο HAAM.py -> Channelblock):
      - Κλάδος 1: 3x3 Dilated Conv (dilation=3, padding=3) + BN + ReLU
      - Κλάδος 2: 5x5 Conv (padding=2) + BN + ReLU
      - Συνένωση -> Global Average Pooling -> 2 FC layers (ως 1x1 Conv) + BN + ReLU + Sigmoid -> α
      - Στάθμιση: y = feat1 * α, y1 = feat2 * (1 - α)
      - Συνένωση [y, y1] -> 1x1 Conv + BN + ReLU
    """
    def __init__(self, in_channels, out_channels):
        super(ChannelSelfAttentionBlock, self).__init__()
        self.branch_dilated = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.branch_5x5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        # Global Average Pooling + 2 FC layers (υλοποιημένα με 1x1 Conv2d πάνω σε (B, C, 1, 1))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False),
            _SafeBatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        feat1 = self.branch_dilated(x)
        feat2 = self.branch_5x5(x)

        combined = torch.cat([feat1, feat2], dim=1)
        alpha = self.fc(self.gap(combined))         # (B, out_channels, 1, 1)
        alpha_comp = 1.0 - alpha

        y = feat1 * alpha
        y1 = feat2 * alpha_comp

        out = torch.cat([y, y1], dim=1)
        return self.project(out)


class SpatialSelfAttentionBlock(nn.Module):
    """
    (b) Spatial Self-Attention Block του HAAM (από το επίσημο HAAM.py -> Spatialblock):
      - Κλάδος 3: 3x3 Conv + BN + ReLU -> 1x1 Conv + BN + ReLU -> spatial_data
      - Άθροιση με channel_data -> ReLU -> 1x1 Conv (σε 1 κανάλι) -> Sigmoid -> β
      - Στάθμιση: y = β * channel_data, y1 = (1 - β) * spatial_data
      - Συνένωση [y, y1] -> Conv (kernel_size=size) + BN + ReLU
    """
    def __init__(self, in_channels, out_channels, size=3):
        super(SpatialSelfAttentionBlock, self).__init__()
        self.spatial_branch = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.relu = nn.ReLU(inplace=True)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1, padding=0, bias=True),
            nn.Sigmoid()
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=size, padding=size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, channel_data):
        spatial_data = self.spatial_branch(x)

        fused = self.relu(channel_data + spatial_data)
        beta = self.spatial_gate(fused)             # (B, 1, H, W)
        beta_comp = 1.0 - beta

        y = beta * channel_data
        y1 = beta_comp * spatial_data

        out = torch.cat([y, y1], dim=1)
        return self.project(out)


class HAAM(nn.Module):
    """Hybrid Adaptive Attention Module (HAAM) = Channel Self-Attention + Spatial Self-Attention"""
    def __init__(self, in_channels, out_channels, size=3):
        super(HAAM, self).__init__()
        self.channel_block = ChannelSelfAttentionBlock(in_channels, out_channels)
        self.spatial_block = SpatialSelfAttentionBlock(in_channels, out_channels, size=size)

    def forward(self, x):
        channel_data = self.channel_block(x)
        haam_data = self.spatial_block(x, channel_data)
        return haam_data


class DoubleHAAM(nn.Module):
    """Δύο διαδοχικά HAAM modules ανά επίπεδο του U-Net (όπως στο Figure 1 του AAU-Net paper)."""
    def __init__(self, in_channels, out_channels, size=3):
        super(DoubleHAAM, self).__init__()
        self.block = nn.Sequential(
            HAAM(in_channels, out_channels, size=size),
            HAAM(out_channels, out_channels, size=size)
        )

    def forward(self, x):
        return self.block(x)


class up_conv(nn.Module):
    """Upsample (x2) => Conv2d 3x3 => BatchNorm2d => ReLU"""
    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.up(x)


class AAU_Net(nn.Module):
    """
    AAU-Net (Adaptive Attention U-Net) για κατάτμηση υπερήχων.
    Κανάλια ανά επίπεδο (Figure 1 του paper): dims = [32, 64, 128, 256, 512].
    """
    def __init__(self, n_classes=4, img_ch=1, dims=(32, 64, 128, 256, 512)):
        super(AAU_Net, self).__init__()
        self.name = 'AAU_Net'
        self.n_classes = n_classes

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder με DoubleHAAM σε κάθε επίπεδο
        self.Conv1 = DoubleHAAM(img_ch, dims[0])
        self.Conv2 = DoubleHAAM(dims[0], dims[1])
        self.Conv3 = DoubleHAAM(dims[1], dims[2])
        self.Conv4 = DoubleHAAM(dims[2], dims[3])
        self.Conv5 = DoubleHAAM(dims[3], dims[4])

        # Decoder με Upsampling + Skip Connections + DoubleHAAM
        self.Up5 = up_conv(ch_in=dims[4], ch_out=dims[3])
        self.Up_conv5 = DoubleHAAM(dims[3] * 2, dims[3])

        self.Up4 = up_conv(ch_in=dims[3], ch_out=dims[2])
        self.Up_conv4 = DoubleHAAM(dims[2] * 2, dims[2])

        self.Up3 = up_conv(ch_in=dims[2], ch_out=dims[1])
        self.Up_conv3 = DoubleHAAM(dims[1] * 2, dims[1])

        self.Up2 = up_conv(ch_in=dims[1], ch_out=dims[0])
        self.Up_conv2 = DoubleHAAM(dims[0] * 2, dims[0])

        # Τελικό Layer 1x1 (επιστρέφει raw logits για τις 4 κλάσεις)
        self.Conv_1x1 = nn.Conv2d(dims[0], n_classes, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        # Encoder
        x1 = self.Conv1(x)

        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)

        # Decoder
        d5 = self.Up5(x5)
        if d5.shape[2:] != x4.shape[2:]:
            d5 = F.interpolate(d5, size=x4.shape[2:], mode='bilinear', align_corners=False)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        if d4.shape[2:] != x3.shape[2:]:
            d4 = F.interpolate(d4, size=x3.shape[2:], mode='bilinear', align_corners=False)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        if d3.shape[2:] != x2.shape[2:]:
            d3 = F.interpolate(d3, size=x2.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        if d2.shape[2:] != x1.shape[2:]:
            d2 = F.interpolate(d2, size=x1.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        logits = self.Conv_1x1(d2)
        return logits
