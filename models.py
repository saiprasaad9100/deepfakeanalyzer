
import torch
import torch.nn as nn
import timm


MODEL_NAMES = [
    "convnext",
    "fft",
    "convnext_fft",
    "resnet50",
    "efficientnet_b3",
    "xception"
]


class DeepfakeModel(nn.Module):

    def __init__(self, model_name, pretrained=False):
        super().__init__()

        self.model_name = model_name

        backbone_names = {
            "convnext": "convnext_tiny",
            "fft": "convnext_tiny",
            "convnext_fft": "convnext_tiny",
            "resnet50": "resnet50",
            "efficientnet_b3": "efficientnet_b3",
            "xception": "legacy_xception"
        }

        if model_name not in backbone_names:
            raise ValueError(f"Unknown model: {model_name}")

        backbone_name = backbone_names[model_name]

        if model_name == "xception":
            # timm's Xception implementation
            backbone_name = "legacy_xception"

        self.spatial = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg"
        )

        features = self.spatial.num_features

        if model_name == "convnext_fft":
            self.frequency = timm.create_model(
                "convnext_tiny",
                pretrained=pretrained,
                num_classes=0,
                global_pool="avg"
            )

            self.classifier = nn.Sequential(
                nn.Linear(features * 2, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 2)
            )

        else:
            self.classifier = nn.Linear(features, 2)

    def forward(self, x):

        if self.model_name == "fft":
            x = make_fft_image(x)
            features = self.spatial(x)

        elif self.model_name == "convnext_fft":
            fft_x = make_fft_image(x)

            spatial_features = self.spatial(x)
            frequency_features = self.frequency(fft_x)

            features = torch.cat(
                [spatial_features, frequency_features],
                dim=1
            )

        else:
            features = self.spatial(x)

        return self.classifier(features)


def make_fft_image(x):
    """
    Convert a batch of RGB images into normalized
    log-magnitude FFT representations.
    """

    fft = torch.fft.fft2(x.float(), dim=(-2, -1))
    fft = torch.fft.fftshift(fft, dim=(-2, -1))

    magnitude = torch.log1p(torch.abs(fft))

    minimum = magnitude.amin(
        dim=(-2, -1),
        keepdim=True
    )

    maximum = magnitude.amax(
        dim=(-2, -1),
        keepdim=True
    )

    magnitude = (magnitude - minimum) / (
        maximum - minimum + 1e-8
    )

    return magnitude


def build_model(model_name, pretrained=False):
    return DeepfakeModel(
        model_name=model_name,
        pretrained=pretrained
    )
