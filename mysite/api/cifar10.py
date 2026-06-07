from fastapi import FastAPI, File, UploadFile, HTTPException
import io
from  PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from fastapi import APIRouter

CIFAR10Classification_app = APIRouter(prefix="/CIFAR10Classification", tags=["CIFAR10Classification predict"])

class CIFAR10Classification(nn.Module):
    def __init__(self):
        super(CIFAR10Classification, self).__init__()
        self.first = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256*4*4, 512),
            nn.ReLU(),
            nn.Linear(512, 10)

        )
    def forward(self, image):
      image = self.first(image)
      image = self.second(image)
      return image


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CIFAR10Classification()
model.load_state_dict(torch.load(r"C:\Users\user\PycharmProjects\ALL_Pytorch\mysite\models\CIFAR10_model.pth", map_location=device))
model.to(device)
model.eval()


transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])


@CIFAR10Classification_app.post('/predict')
async def predict_number(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=404, detail="No image")
        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        image_tensor = transforms(img).unsqueeze_(0).to(device)

        with torch.no_grad():
            y_pred = model(image_tensor)
            pred = y_pred.argmax(dim=1).item()

        return{'Answer': pred}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
