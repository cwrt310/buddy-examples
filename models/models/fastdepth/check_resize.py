"""Run the FastDepth decoder and check all five nearest-neighbor upsamplers on CPU."""
import argparse
from pathlib import Path
import sys

import torch
from torch import fx
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream"))
from models import MobileNetSkipAdd


class CheckResize(fx.Interpreter):
    def __init__(self, graph):
        super().__init__(graph)
        self.stages = []

    def call_function(self, target, args, kwargs):
        output = super().call_function(target, args, kwargs)
        if target is F.interpolate:
            source = args[0]
            if kwargs.get("mode") != "nearest" or kwargs.get("scale_factor") != 2:
                raise ValueError(f"Unexpected interpolation options: {kwargs}")
            expected = source.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
            torch.testing.assert_close(output, expected, atol=0, rtol=0)
            self.stages.append(tuple(source.shape))
            print(f"Resize {len(self.stages)}: {tuple(source.shape)} -> {tuple(output.shape)}")
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Optional strict, unpruned state_dict")
    args = parser.parse_args()
    torch.manual_seed(0)
    model = MobileNetSkipAdd(output_size=(224, 224), pretrained=False).cpu().eval()
    if args.weights:
        state = torch.load(args.weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("state_dict", state), strict=True)
    image = torch.rand(1, 3, 224, 224)
    with torch.inference_mode():
        eager = model(image)
        check = CheckResize(fx.symbolic_trace(model))
        output = check.run(image)
    expected = [(1, 512, 7, 7), (1, 256, 14, 14), (1, 128, 28, 28),
                (1, 64, 56, 56), (1, 32, 112, 112)]
    if check.stages != expected:
        raise ValueError(f"Unexpected decoder stages: {check.stages}")
    if output.shape != (1, 1, 224, 224) or not output.isfinite().all():
        raise ValueError("Expected a finite 1 x 1 x 224 x 224 depth tensor")
    torch.testing.assert_close(output, eager, atol=0, rtol=0)
    print("PASS: five Resize operations and the full CPU forward match.")


if __name__ == "__main__":
    main()
