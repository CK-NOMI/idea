"""Validate device arithmetic and raw native MTP tensors before model execution."""
import json
from pathlib import Path
import sys
import torch
from safetensors import safe_open

def main(model_dir):
    folder = Path(model_dir)
    config = json.loads((folder / "config.json").read_text())["text_config"]
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    mtp = sorted(key for key in index if key.startswith("mtp."))
    assert config["mtp_num_hidden_layers"] == 1 and len(mtp) == 15
    device = torch.device("cuda:0")
    assert torch.cuda.is_bf16_supported()
    a = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16, device=device)
    assert (a @ a).float().tolist() == [[7, 10], [15, 22]]
    details = {}
    for key in mtp:
        with safe_open(str(folder / index[key]), framework="pt", device="cpu") as f:
            tensor = f.get_tensor(key)
            sample = tensor.flatten()[:1024].float()
            assert tensor.numel() and sample.isfinite().all() and tensor.is_floating_point()
            details[key] = {"shape": list(tensor.shape), "dtype":str(tensor.dtype),
                            "sample_max_abs": float(sample.abs().max())}
    assert any(t["sample_max_abs"] > 0 for t in details.values())
    print(json.dumps({"success":True, "gpu":torch.cuda.get_device_name(0),
                      "capability":torch.cuda.get_device_capability(0), "torch":torch.__version__,
                      "torch_cuda":torch.version.cuda, "bf16_matmul_checked":True,
                      "total_bytes":torch.cuda.get_device_properties(0).total_memory,
                      "mtp_layers":config["mtp_num_hidden_layers"], "native_tensors":details}, indent=2))

if __name__ == "__main__":
    main(sys.argv[1])
