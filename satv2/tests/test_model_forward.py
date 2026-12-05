import os
import sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from satv2 import Satv2Config, SegmentAnyTreeV2
from satv2.losses import total_loss

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
# small config for a fast integration check
cfg = Satv2Config(enc_depths=(1,1,1,2,1), enc_channels=(24,48,96,192,96),
                  enc_num_head=(2,4,8,16,8), dec_depths=(1,1,1,1),
                  dec_channels=(48,96,192,96), dec_num_head=(4,8,16,8),
                  num_queries=64, decoder_layers=3, drop_path=0.0)
m = SegmentAnyTreeV2(cfg).to(dev)
n_params = sum(p.numel() for p in m.parameters())
print(f"model params: {n_params/1e6:.2f}M (small test config)")

N = 3000
coord = torch.rand(N,3,device=dev)*15.0
data = dict(coord=coord, feat=coord.clone(), grid_size=0.2,
            batch=torch.zeros(N,dtype=torch.long,device=dev))
gt_sem = torch.randint(0,3,(N,),device=dev)
gt_inst = torch.randint(0,8,(N,),device=dev); gt_inst[gt_sem==0]=0

m.train()
out = m(data, use_isa=True, gt_tree_mask=(gt_sem>0))
print("feat", tuple(out["feat"].shape), "sem_logits", tuple(out["sem_logits"].shape),
      "embedding", tuple(out["embedding"].shape))
print("mask_logits", tuple(out["mask_logits"].shape), "scores", tuple(out["scores"].shape),
      "tree voxels", int(out["tree_mask"].sum()))
assert out["feat"].shape == (N,128)
assert out["sem_logits"].shape == (N,3)
assert out["mask_logits"].shape[0] == 64 and out["mask_logits"].shape[1] == N

losses = total_loss(out, gt_sem, gt_inst, cfg, use_instance=True)
print("losses:", {k: round(float(v),4) for k,v in losses.items()})
losses["total"].backward()
gnorm = sum(p.grad.norm().item()**2 for p in m.parameters() if p.grad is not None)**0.5
print(f"backward OK, grad norm {gnorm:.3f}")
print("FULL MODEL FORWARD+LOSS+BACKWARD OK on", dev)
