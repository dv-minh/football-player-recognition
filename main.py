import torch
import torchvision
import cv2
import ultralytics

print("Torch       :", torch.__version__)
print("Torchvision :", torchvision.__version__)
print("OpenCV      :", cv2.__version__)
print("Ultralytics :", ultralytics.__version__)
print("CUDA available?:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU name    :", torch.cuda.get_device_name(0))
    # Small test computation on the GPU
    x = torch.rand(1000, 1000, device="cuda")
    print("GPU compute OK:", (x @ x).shape)