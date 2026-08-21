import io
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException, UploadFile, File
import uvicorn
from PIL import Image
from torchvision import transforms


class GameNet(nn.Module):
    def __init__(self):
        super(GameNet, self).__init__()

        self.first = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self._to_linear = None
        self._get_linear_size()

        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self._to_linear, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(32, 6)

        )

    def _get_linear_size(self):
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            x = self.first(x)
            self._to_linear = x.numel()

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

index_to_label = {
    0: "paper",
    1: "rock",
    2: "scissors",

}

image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

model = GameNet
try:
    model.load_state_dict(torch.load('game.pth', map_location=device))
    print("Модель успешно загружена!")
except Exception as e:
    print(f"Ошибка загрузки весов: {e}. Работаем с пустой моделью.")

model.to(device)
model.eval()

app = FastAPI()


@app.post('/predict')
async def predict_trash(file: UploadFile = File(...)):
    try:
        # 1. Читаем файл
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Файл пуст")

        # 2. Открываем как изображение и применяем трансформации
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        input_tensor = image_transforms(image).unsqueeze(0).to(device)

        # 3. Предсказание
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            pred_ind = torch.argmax(probabilities).item()
            confidence = probabilities[pred_ind].item() * 100  # Уверенность в %

        return {
            'Индекс': pred_ind,
            'Класс': index_to_label.get(pred_ind, "Unknown"),
            'Уверенность': f"{round(confidence, 2)}%"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8000)

