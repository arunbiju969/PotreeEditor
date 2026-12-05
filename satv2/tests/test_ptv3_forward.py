import os
import sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from satv2.backbone.ptv3 import PointTransformerV3, Point

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
N = 4096
coord = torch.rand(N, 3, device=dev) * 20.0
feat = coord.clone()  # in_channels=3 (xyz)
data = dict(coord=coord, feat=feat, grid_size=0.2,
            batch=torch.zeros(N, dtype=torch.long, device=dev))

# small config first (fast integration check)
m = PointTransformerV3(
    in_channels=3, order=("z", "z-trans", "hilbert", "hilbert-trans"),
    stride=(2, 2, 2, 2), enc_depths=(1, 1, 1, 2, 1),
    enc_channels=(24, 48, 96, 192, 96), enc_num_head=(2, 4, 8, 16, 8),
    enc_patch_size=(1024,)*5, dec_depths=(1, 1, 1, 1),
    dec_channels=(48, 96, 192, 96), dec_num_head=(4, 8, 16, 8),
    dec_patch_size=(1024,)*4, enable_flash=False, enable_rpe=False,
    upcast_attention=True, upcast_softmax=True, drop_path=0.0,
).to(dev).eval()

with torch.no_grad():
    out = m(data)
print("output type:", type(out).__name__)
print("feat shape:", tuple(out.feat.shape), "expected (N, dec_channels[0]=48)")
assert out.feat.shape[0] == N, "point count preserved"
assert out.feat.shape[1] == 48
print("PTv3 FORWARD OK on", dev)
