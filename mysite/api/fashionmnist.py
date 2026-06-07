from fastapi import FastAPI, File, UploadFile, HTTPException
import io
from  PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
from fastapi import APIRouter

fashionmnist_app = APIRouter(prefix="/fashionmnist", tags=["fashionmnis predict"])

class FashionDataset(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
        )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(32*14*14, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )

  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



model = FashionDataset()
model.load_state_dict(torch.load(r"C:\Users\user\PycharmProjects\ALL_Pytorch\mysite\models\FashionMNIST_model.pth", map_location=device))
model.to(device)
model.eval()


transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

@fashionmnist_app.post('/predict')
async def predict_number(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=404, detail="No image")
        img = Image.open(io.BytesIO(image_data))
        image_tensor = transforms(img).unsqueeze_(0).to(device)

        with torch.no_grad():
            y_pred = model(image_tensor)
            pred = y_pred.argmax(dim=1).item()

        return{'Answer': pred}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
