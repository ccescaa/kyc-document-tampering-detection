"""TruFor adapter shared by document and receipt experiments."""

from pathlib import Path
from types import SimpleNamespace
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F


class Detector:
    def __init__(
        self, source, weights="pretrained_models/weights/trufor.pth.tar", max_side=2048
    ):
        source = Path(source).resolve()
        sys.path.insert(0, str(source))
        previous = Path.cwd()
        try:
            os.chdir(source)
            from lib.config import config, update_config
            from lib.utils import get_model

            opts = SimpleNamespace(
                experiment="trufor_ph3", opts=["TEST.MODEL_FILE", str(weights)]
            )
            update_config(config, opts)
            checkpoint = torch.load(
                config.TEST.MODEL_FILE, map_location="cpu", weights_only=False
            )
            self.model = get_model(config)
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model = self.model.cuda().eval()
        finally:
            os.chdir(previous)
        self.max_side = max_side

    @torch.inference_mode()
    def predict(self, rgb):
        height, width = rgb.shape[:2]
        x = (
            torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()[None]
            / 256.0
        )
        if max(height, width) > self.max_side:
            x = F.interpolate(
                x,
                scale_factor=self.max_side / max(height, width),
                mode="bilinear",
                align_corners=False,
            )
        x = x.cuda()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        pred, conf, det, _ = self.model(x)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        loc = F.softmax(pred, dim=1)[:, 1:2]
        conf = conf.sigmoid()
        if loc.shape[-2:] != (height, width):
            loc = F.interpolate(
                loc, size=(height, width), mode="bilinear", align_corners=False
            )
            conf = F.interpolate(
                conf, size=(height, width), mode="bilinear", align_corners=False
            )
        return (
            loc[0, 0].cpu().numpy().astype(np.float16),
            conf[0, 0].cpu().numpy().astype(np.float16),
            det.sigmoid().item(),
            seconds,
        )
