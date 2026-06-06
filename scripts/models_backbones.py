from typing import Optional

import torch
import torch.nn as nn
import timm


def reset_classifier_head(model: nn.Module, num_classes: int) -> nn.Module:
    """
    Replace only the final classifier head for the target number of classes.
    Backbone/body is kept unchanged.
    """
    if hasattr(model, "reset_classifier"):
        model.reset_classifier(num_classes=num_classes)
        return model

    if hasattr(model, "head") and isinstance(model.head, nn.Linear):
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
        return model

    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Linear):
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return model

    raise ValueError("Could not reset classifier head for this model.")


def create_timm_model(
    model_name: str,
    num_classes: int = 5,
    pretrained: bool = True,
) -> nn.Module:
    """
    Create a timm model and replace only the classifier head.
    """
    model = timm.create_model(model_name, pretrained=pretrained)
    model = reset_classifier_head(model, num_classes=num_classes)
    return model


def build_model(
    model_name: str,
    num_classes: int = 5,
    pretrained: bool = True,
) -> nn.Module:
    """
    Unified model builder.
    Only backbone is loaded; only classifier head is replaced.
    """
    supported_models = {
        "resnet50": "resnet50",
        "deit_small_patch16_224": "deit_small_patch16_224",
        "swin_tiny_patch4_window7_224": "swin_tiny_patch4_window7_224",
        "convnext_tiny": "convnext_tiny",
        "convnext_small": "convnext_small",
        "convnext_base": "convnext_base",
        "resnext50_32x4d": "resnext50_32x4d",
        "resnext101_32x8d": "resnext101_32x8d",
        "resnext101_64x4d": "resnext101_64x4d",
        "regnety_016": "regnety_016",
        "regnety_032": "regnety_032",
        "regnetx_032": "regnetx_032",
    }

    if model_name not in supported_models:
        raise ValueError(
            f"Unsupported model_name: {model_name}. "
            f"Supported models: {list(supported_models.keys())}"
        )

    timm_name = supported_models[model_name]
    return create_timm_model(
        model_name=timm_name,
        num_classes=num_classes,
        pretrained=pretrained,
    )