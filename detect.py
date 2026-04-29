import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import pandas as pd

from einops import rearrange, repeat
from functools import partial
from torchvision.transforms.functional import resize
from torchvision.transforms.functional import to_pil_image

# -----------------------------
# CONFIG
# -----------------------------
IMAGE_DIR = "images"
OUTPUT_DIR = "outputs"
WEIGHTS_PATH = "weights/yolov3_tiny.pth"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# COCO LABELS
# -----------------------------
COCO_NAMES = [
    'person','bicycle','car','motorbike','aeroplane','bus','train','truck','boat','traffic light',
    'fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow',
    'elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee',
    'skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard',
    'tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple',
    'sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair','sofa',
    'pottedplant','bed','diningtable','toilet','tvmonitor','laptop','mouse','remote','keyboard',
    'cell phone','microwave','oven','toaster','sink','refrigerator','book','clock','vase',
    'scissors','teddy bear','hair drier','toothbrush'
]

ANCHORS_V3_TINY = [[(10,14),(23,27),(37,58)],[(81,82),(135,169),(344,319)]]
actV3 = nn.LeakyReLU(0.1, inplace=True)

# -----------------------------
# MODEL
# -----------------------------
class Conv(nn.Sequential):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=actV3):
        super().__init__(
            nn.Conv2d(c1, c2, k, s, k//2 if p is None else p, groups=g, bias=False),
            nn.BatchNorm2d(c2),
            act
        )

def MaxPool(stride):
    return nn.Sequential(nn.ZeroPad2d((0,1,0,1)), nn.MaxPool2d(2, stride))

class BackboneV3Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        conv = partial(Conv, act=actV3)
        self.b1 = nn.Sequential(
            conv(3,16,3), MaxPool(2),
            conv(16,32,3), MaxPool(2),
            conv(32,64,3), MaxPool(2),
            conv(64,128,3), MaxPool(2),
            conv(128,256,3)
        )
        self.b2 = nn.Sequential(
            MaxPool(2),
            conv(256,512,3),
            MaxPool(1),
            conv(512,1024,3)
        )

    def forward(self, x):
        x16 = self.b1(x)
        x32 = self.b2(x16)
        return x16, x32

class HeadV3Tiny(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b0 = Conv(c, 256, 1)
        self.b1 = Conv(256, 128, 1)

    def forward(self, x16, x32):
        p32 = self.b0(x32)
        p16 = torch.cat([F.interpolate(self.b1(p32), scale_factor=2), x16], 1)
        return p16, p32

@torch.no_grad()
def make_anchors_ab(feats, strides, anchors, scales):
    xys, awhs, strides2, scales2 = [], [], [], []
    for x, awh, stride, scale in zip(feats, anchors, strides, scales):
        awh = torch.tensor(awh, device=x.device).float()
        a, h, w = awh.shape[0], x.shape[2], x.shape[3]

        sx = (torch.arange(w, device=x.device) + 0.5) * stride
        sy = (torch.arange(h, device=x.device) + 0.5) * stride
        sy, sx = torch.meshgrid(sy, sx, indexing='ij')

        xy = repeat(torch.stack([sx, sy], -1), 'h w c -> (a h w) c', a=a)
        awh = repeat(awh, 'a c -> (a h w) c', h=h, w=w)

        xys.append(xy)
        awhs.append(awh)
        strides2.append(torch.full((a*h*w,1), stride, device=x.device))
        scales2.append(torch.full((a*h*w,1), scale, device=x.device))

    return torch.cat(xys), torch.cat(awhs), torch.cat(strides2), torch.cat(scales2)

class DetectV3(nn.Module):
    def __init__(self, nc):
        super().__init__()
        self.nc = nc
        self.strides = [16,32]
        self.scales = [1,1]
        self.anchors = ANCHORS_V3_TINY

        self.cv = nn.ModuleList([
            nn.Sequential(Conv(384,256,3), nn.Conv2d(256,(nc+5)*3,1)),
            nn.Sequential(Conv(256,512,3), nn.Conv2d(512,(nc+5)*3,1))
        ])

    def forward(self, xs):
        sxy, awh, strides, scales = make_anchors_ab(xs, self.strides, self.anchors, self.scales)

        feats = [
            rearrange(c(x), 'b (a f) h w -> b (a h w) f', f=self.nc+5)
            for x, c in zip(xs, self.cv)
        ]

        xy, wh, obj, cls = torch.cat(feats,1).split((2,2,1,self.nc), -1)

        xy = strides * ((xy.sigmoid() - 0.5) * scales) + sxy
        wh = awh * wh.exp()

        box = torch.cat([xy - wh/2, xy + wh/2], -1)

        return torch.cat([box, obj.sigmoid(), cls.sigmoid()], -1)

class Yolov3Tiny(nn.Module):
    def __init__(self, nc=80):
        super().__init__()
        self.net = BackboneV3Tiny()
        self.fpn = HeadV3Tiny(1024)
        self.head = DetectV3(nc)

    def forward(self, x):
        x16, x32 = self.net(x)
        p16, p32 = self.fpn(x16, x32)
        return self.head([p16, p32])

@torch.no_grad()
def nms(preds, conf=0.3, iou=0.5):
    scores = preds[...,4]
    keep = scores > conf
    preds = preds[keep]

    if len(preds) == 0:
        return preds

    idx = torchvision.ops.nms(preds[:,:4], preds[:,4], iou)
    return preds[idx]

# -----------------------------
# MAIN EXECUTION
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = Yolov3Tiny().to(device).eval()
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))

results_log = []

for img_name in os.listdir(IMAGE_DIR):
    img_path = os.path.join(IMAGE_DIR, img_name)

    img_u8 = resize(torchvision.io.read_image(img_path), (640,640))
    img = (img_u8.float() / 255.0).to(device)

    # GPU inference
    start = time.time()
    preds_gpu = model(img.unsqueeze(0))[0]
    preds_gpu = nms(preds_gpu)
    gpu_time = time.time() - start

    # CPU inference
    model_cpu = Yolov3Tiny().eval()
    model_cpu.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))

    start = time.time()
    preds_cpu = model_cpu(img.cpu().unsqueeze(0))[0]
    preds_cpu = nms(preds_cpu)
    cpu_time = time.time() - start

    # Draw boxes
    if len(preds_gpu) > 0:
        boxes = preds_gpu[:,:4].cpu()
        cls = preds_gpu[:,5:].argmax(-1)
        labels = [COCO_NAMES[i] for i in cls]

        out = torchvision.utils.draw_bounding_boxes(img_u8, boxes, labels, width=2)
        out_path = os.path.join(OUTPUT_DIR, img_name)
        torchvision.io.write_png(out, out_path)

    print(f"{img_name} -> CPU: {cpu_time:.4f}s | GPU: {gpu_time:.4f}s")

    results_log.append({
        "image": img_name,
        "cpu_time": cpu_time,
        "gpu_time": gpu_time
    })

# Save CSV
df = pd.DataFrame(results_log)
df.to_csv("results.csv", index=False)

print("\nResults saved to results.csv")