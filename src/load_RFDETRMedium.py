
from rfdetr import RFDETRMedium
import torch

images = []

model = RFDETRMedium(resolution=640, num_classes=1)
model.train(dataset_dir=r"dog and cat.v1i.coco", epochs=10, batch_size=8, grad_accum_steps=2, num_workers=0)
print("Model saved")