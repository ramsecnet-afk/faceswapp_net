"""Solo inferencia sintética; no guarda imágenes ni actualiza pesos."""
import hashlib
import json
import random
import statistics
import time
from pathlib import Path

import torch
from runtime_p0 import FloatHead, ROOT, net


@torch.inference_mode()
def main() -> None:
    path = ROOT / "version9/checkpoints/best.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "a239a23103ef2be0e9051f4b371fd0ff21580978136597668db0e6722dd83fcd"
    torch.manual_seed(20261231)
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    model = net.Generator(image_size=256, embedding_dim=512).eval().cuda()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.final_conv = FloatHead(*model.final_conv)
    x = torch.rand(8, 3, 256, 256, device="cuda") * 2 - 1
    z = torch.nn.functional.normalize(torch.randn(8, 512, device="cuda"))
    reference = torch.cat([model(x[i:i+1], z[i:i+1]) for i in range(8)])
    cases = [(n, cl, bf) for n in (1, 4, 8) for cl in (False, True) for bf in (False, True)]
    rng = random.Random(20261231)
    results = {}
    for _ in range(5):
        rng.shuffle(cases)
        for n, cl, bf in cases:
            fmt = torch.channels_last if cl else torch.contiguous_format
            model.to(memory_format=fmt)
            inputs = x.contiguous(memory_format=fmt)
            def run() -> torch.Tensor:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf):
                    return torch.cat([model(inputs[i:i+n], z[i:i+n]) for i in range(0, 8, n)])
            for _ in range(2):
                run()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(5):
                out = run()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000 / 40
            peak = torch.cuda.max_memory_allocated()
            assert out.shape == reference.shape and out.dtype == torch.float32
            assert torch.isfinite(out).all()
            delta = (out - reference).abs()
            key = f"{n}-{'NHWC' if cl else 'NCHW'}-{'BF16' if bf else 'FP32'}"
            row = results.setdefault(key, dict(times=[], peak=0, mae=0, maximum=0))
            row["times"].append(ms)
            row["peak"] = max(peak, row["peak"])
            row["mae"] = max(row["mae"], delta.mean().item())
            row["maximum"] = max(row["maximum"], delta.max().item())
    for row in results.values():
        row["median_ms_per_frame"] = statistics.median(row["times"])
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          checkpoint=digest, results=results), allow_nan=False))


if __name__ == "__main__":
    main()
