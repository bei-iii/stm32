from fastapi import FastAPI
import torch
import numpy as np
from pydantic import BaseModel
from libs.modelll import ECG_Inception, PPG_Inception
import uvicorn
import os

# 加载模型（和你训练的完全一样）
class GlucoseModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ecg_net = ECG_Inception()
        self.ppg_net = PPG_Inception()
        self.regressor = torch.nn.Linear(3, 1)

    def forward(self, ecg, ppg, temp):
        out1 = self.ecg_net(ecg)
        out2 = self.ppg_net(ppg)
        out3 = temp.unsqueeze(1)
        fused = torch.cat([out1, out2, out3], dim=1)
        return self.regressor(fused).squeeze()

# 初始化
app = FastAPI()
device = torch.device("cpu")
model = GlucoseModel()

# 加载你训练好的模型
model.load_state_dict(torch.load("best_glucose_all.pth", map_location=device))
model.eval()

# 输入格式
class InputData(BaseModel):
    ecg: list
    ppg: list
    temp: float

# 预测接口
@app.post("/predict")
def predict(data: InputData):
    ecg = torch.tensor(data.ecg, dtype=torch.float32).unsqueeze(0)
    ppg = torch.tensor(data.ppg, dtype=torch.float32).unsqueeze(0)
    temp = torch.tensor(data.temp, dtype=torch.float32)

    with torch.no_grad():
        glucose = model(ecg, ppg, temp).item()

    return {"glucose": round(glucose, 2)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)