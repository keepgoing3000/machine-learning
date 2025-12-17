import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# src.utils -> utils로 수정된 import 유지
from utils import KEYPOINT_ORDER, LABEL_MAP, UnifiedCvatParser

class AIHubDataset(Dataset):
    def __init__(self, xml_dir, is_train=True):
        self.data = []
        self.labels = []
        
        # XML 파일 목록 로드
        self.xml_files = [os.path.join(xml_dir, f) for f in os.listdir(xml_dir) if f.endswith('.xml')]
        
        print(f"📂 {xml_dir} 로딩 중... (총 {len(self.xml_files)}개 파일)")
        self._parse_all_xmls()
        
        if len(self.data) == 0:
            print("⚠️ [치명적 오류] 데이터가 하나도 로드되지 않았습니다. (여전히 문제가 있음)")
            return

        self.data = np.array(self.data, dtype=np.float32)
        
        # 정규화 (Standardization)
        if is_train:
            self.mean = np.mean(self.data, axis=0)
            self.std = np.std(self.data, axis=0) + 1e-7
            np.save("mean.npy", self.mean)
            np.save("std.npy", self.std)
        else:
            if os.path.exists("mean.npy"):
                self.mean = np.load("mean.npy")
                self.std = np.load("std.npy")
            else:
                self.mean = 0
                self.std = 1
        
        # 정규화 적용
        self.data = (self.data - self.mean) / self.std
        print(f"✅ 총 {len(self.data)}개 유효 프레임(Vector) 로드 완료!")

    def _parse_all_xmls(self):
        for xml_path in self.xml_files:
            try:
                self._parse_single_xml(xml_path)
            except Exception as e:
                # print(f"Error {xml_path}: {e}") 
                pass

    def _parse_single_xml(self, xml_path):
        # 1. 파싱
        parser = UnifiedCvatParser(xml_path)
        parsed_data = parser.parse() 
        if not parsed_data: return

        # 2. 라벨 결정
        file_label = None
        found_labels = set()
        for frame_info in parsed_data.values():
            for box in frame_info['boxes']:
                found_labels.add(box['label'])
        
        for label_str in found_labels:
            if not label_str: continue
            for key in LABEL_MAP:
                if key in label_str.lower():
                    file_label = LABEL_MAP[key]
                    break
            if file_label is not None: break
        
        if file_label is None: return 

        # 3. 데이터 추출
        for frame_num, content in parsed_data.items():
            skeletons = content['skeletons']
            
            for person_id, parts in skeletons.items():
                
                # [🔥 핵심 수정] 오타(공백 2칸) 자동 수정 기능 추가
                # 'Right  hip' -> 'Right hip'으로 키 이름을 변경
                clean_parts = {}
                for k, v in parts.items():
                    clean_key = k.replace('  ', ' ') # 공백 2칸을 1칸으로 변경
                    clean_parts[clean_key] = v
                parts = clean_parts # 수정된 딕셔너리로 교체

                # 관절 개수 확인
                if len(parts) < len(KEYPOINT_ORDER):
                    continue
                
                # 필수 관절 존재 확인
                is_valid = True
                for kname in KEYPOINT_ORDER:
                    if kname not in parts:
                        is_valid = False
                        break
                if not is_valid: continue

                # 중심 보정 (Pelvis 기준)
                pelvis_pt = parts["Pelvis"]
                vector = []
                
                for kname in KEYPOINT_ORDER:
                    curr_pt = parts[kname]
                    rel_x = curr_pt[0] - pelvis_pt[0]
                    rel_y = curr_pt[1] - pelvis_pt[1]
                    vector.extend([rel_x, rel_y])
                
                self.data.append(vector)
                self.labels.append(file_label)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = torch.FloatTensor(self.data[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

def get_loaders(batch_size=32):
    # 절대 경로 유지
    base_path = r"C:\Users\minsub\OneDrive\Desktop\stranger\dataset"
    train_dir = os.path.join(base_path, "train_xml")
    val_dir = os.path.join(base_path, "val_xml")
    
    if not os.path.exists(train_dir): 
        print(f"❌ 경로 없음: {train_dir}")
        return None, None

    train_dataset = AIHubDataset(train_dir, is_train=True)
    
    val_loader = None
    if os.path.exists(val_dir) and len(os.listdir(val_dir)) > 0:
        val_dataset = AIHubDataset(val_dir, is_train=False)
        if len(val_dataset) > 0:
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    if len(train_dataset) == 0: 
        print("❌ 학습 데이터가 0개입니다.")
        return None, None

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    return train_loader, val_loader

if __name__ == "__main__":
    get_loaders()