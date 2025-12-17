import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import get_loaders
from utils import get_device

class BehaviorMLP(nn.Module):
    def __init__(self, input_dim=34, num_classes=8):
        super(BehaviorMLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.4), # Dropout 약간 증가
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.model(x)

def train():
    BATCH_SIZE = 64
    # [수정] 학습률을 낮춰서 진동을 줄임
    LEARNING_RATE = 0.0005 
    EPOCHS = 30
    
    device = get_device()
    print(f"🚀 학습 시작! (Device: {device})")
    
    train_loader, val_loader = get_loaders(BATCH_SIZE)
    if train_loader is None: return

    model = BehaviorMLP(input_dim=34, num_classes=8).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # [추가] 학습률 스케줄러: 10 epoch마다 학습률을 절반으로 줄임
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        # 스케줄러 작동
        scheduler.step()
            
        # 검증
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.4f} | Val Acc: {accuracy:.2f}% | LR: {current_lr:.6f}")

    print("\n💾 모델 저장 중...")
    torch.save(model.state_dict(), "behavior_mlp_model.pth")
    print("✅ 모델 저장 완료")

if __name__ == '__main__':
    train()