from __future__ import annotations
import numpy as np, torch, torch.nn.functional as F, torchvision
from lab.common import DATA

IMAGE_SIZE, BATCH_SIZE, INFER_BATCH, NUM_WORKERS = 64, 128, 256, 2
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)
_NORM_CACHE = {}

def _mean_std(device, dtype):
    key = (str(device), dtype)
    if key not in _NORM_CACHE:
        _NORM_CACHE[key] = (
            torch.tensor(MEAN, device=device, dtype=dtype).view(1, 3, 1, 1),
            torch.tensor(STD, device=device, dtype=dtype).view(1, 3, 1, 1),
        )
    return _NORM_CACHE[key]

def _preprocess_gpu(x: torch.Tensor) -> torch.Tensor:
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=True)
    m, s = _mean_std(x.device, x.dtype)
    return (x - m).div_(s)

class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"])
        self.y = torch.from_numpy(d[f"y_{split}"]).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]

def build_model(): return torchvision.models.resnet18(num_classes=10)
def make_optimizer(model): return torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE, shuffle=True,
                                       num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH, shuffle=False,
                                       num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True)
def train_one_epoch(model, opt, loader, device):
    torch.backends.cudnn.benchmark = True
    model.to(memory_format=torch.channels_last).train()
    scaler = torch.amp.GradScaler("cuda")
    loss_tensors = []
    for x, y in loader:
        x = _preprocess_gpu(x.to(device, non_blocking=True)).to(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        loss_tensors.append(loss.detach())
    return [float(t.item()) for t in loss_tensors]
def prepare_for_inference(model, device):
    torch.backends.cudnn.benchmark = True
    return model.to(device=device, memory_format=torch.channels_last).half().eval()
@torch.no_grad()
def infer_step(model, x):
    return model(_preprocess_gpu(x).to(dtype=torch.float16, memory_format=torch.channels_last))
