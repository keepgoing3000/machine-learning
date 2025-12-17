import torch
import numpy as np
import os
from train import BehaviorMLP
from utils import ID_TO_KOREAN, get_device

class BehaviorAnalyzer:
    def __init__(self, model_path="behavior_mlp_model.pth"):
        self.device = get_device()
        
        # 모델 구조 초기화
        self.model = BehaviorMLP(input_dim=34, num_classes=8).to(self.device)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
            print(f"✅ 모델 로드 완료: {model_path}")
        else:
            print(f"❌ 오류: 모델 파일({model_path})을 찾을 수 없습니다!")

        # 정규화 파라미터 로드
        if os.path.exists("mean.npy") and os.path.exists("std.npy"):
            self.mean = np.load("mean.npy")
            self.std = np.load("std.npy")
            print("✅ 정규화 통계값(mean/std) 로드 완료")
        else:
            print("⚠️ 경고: 정규화 파일이 없습니다.")
            self.mean = 0
            self.std = 1

    def preprocess(self, keypoints_list):
        data = np.array(keypoints_list, dtype=np.float32)
        data = (data - self.mean) / self.std
        tensor_data = torch.FloatTensor(data).unsqueeze(0).to(self.device)
        return tensor_data

    def predict(self, keypoints_list, default_threshold=0.75):
        """
        행동별로 민감도를 다르게 설정하는 함수
        """
        # 1. 전처리 및 예측
        inputs = self.preprocess(keypoints_list)
        
        with torch.no_grad():
            outputs = self.model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            top_prob, top_idx = torch.max(probs, 1)
            
            predicted_index = top_idx.item()
            confidence = top_prob.item()

        # 2. 행동 이름 가져오기
        # ID_TO_KOREAN = {0: 절도, 1: 폭행, 2: 전도 ...} (utils.py 참조)
        
        # ====================================================
        # [수정된 부분] 행동별 맞춤형 커트라인 설정
        # ====================================================
        # 폭행(1)은 오탐이 많으니 90% 이상 확실할 때만 인정
        # 나머지는 기본(75%) 혹은 조금 더 낮게 설정 가능
        
        custom_thresholds = {
            1: 0.92,  # 폭행 (Assault/Fight) -> 아주 엄격하게 (92% 이상일 때만)
            7: 0.60,  # 이동약자 (Pedestrian) -> 조금만 비슷해도 감지
            # 나머지는 default_threshold (0.75) 따름
        }
        
        # 현재 예측된 행동의 기준값 가져오기 (없으면 기본값)
        final_threshold = custom_thresholds.get(predicted_index, default_threshold)

        # 3. 최종 판단
        if confidence < final_threshold:
            label_korean = "정상 (Normal)"
            # 화면 표시용 확률은 0으로 하거나, 현재 확률 유지
            return label_korean, confidence * 100
        else:
            label_korean = ID_TO_KOREAN.get(predicted_index, "알 수 없음")
            return label_korean, confidence * 100

# 테스트용
if __name__ == "__main__":
    analyzer = BehaviorAnalyzer()
    dummy = [0.0]*34
    print(analyzer.predict(dummy))