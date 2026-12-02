import torch
import torchvision
import cv2
import ultralytics

print("Torch       :", torch.__version__)
print("Torchvision :", torchvision.__version__)
print("OpenCV      :", cv2.__version__)
print("Ultralytics :", ultralytics.__version__)
print("CUDA có dùng được không?:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("Tên GPU     :", torch.cuda.get_device_name(0))
    # Thử tính toán nhỏ trên GPU
    x = torch.rand(1000, 1000, device="cuda")
    print("Tính trên GPU OK:", (x @ x).shape)