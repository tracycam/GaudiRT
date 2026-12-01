"""CPU-only HC preparation contract."""
import sys
import torch
from gaudirt_prep.hc import prepare_hc

fn = torch.zeros((24, 20480), dtype=torch.float32)
fn[0, :4] = torch.tensor([23.795040130615234, -0.12345, 1.0, -1.0])
result = prepare_hc(fn, torch.ones(3), torch.zeros(24))
assert result["weight"].shape == (48, 20480)
assert result["weight"].dtype == torch.bfloat16
reconstructed = result["weight"][:24].float() + result["weight"][24:].float()
mask = fn != 0
assert ((reconstructed[mask] - fn[mask]).abs() / fn[mask].abs()).max() <= 2**-16
assert "_gaudirt_C" not in sys.modules and "gaudirt" not in sys.modules
for invalid in (torch.zeros(24, 1), torch.full((24, 20480), torch.finfo(torch.float32).max)):
    try:
        prepare_hc(invalid, torch.ones(3), torch.zeros(24))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid HC weight accepted")
print("HC CPU preparation passed")
