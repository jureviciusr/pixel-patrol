from pixel_patrol.config import ModelConfig
from pixel_patrol.models.base import ChangeModel


def get_model(cfg: ModelConfig) -> ChangeModel:
    """Model registry. Add new backbones here."""
    if cfg.name == "baseline":
        from pixel_patrol.models.baseline import SpectralIndexModel
        return SpectralIndexModel(**cfg.params)
    if cfg.name == "tessera":
        from pixel_patrol.models.tessera import TesseraModel
        return TesseraModel(weights=cfg.weights, device=cfg.device, **cfg.params)
    if cfg.name == "custom":
        from pixel_patrol.models.custom import CustomSegmentationModel
        return CustomSegmentationModel(weights=cfg.weights, device=cfg.device, **cfg.params)
    raise ValueError(f"Unknown model {cfg.name!r}")


__all__ = ["ChangeModel", "get_model"]
