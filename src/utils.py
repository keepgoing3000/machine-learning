import torch
import xml.etree.ElementTree as ET
from collections import defaultdict
import os
# ==========================================
# 1. 17개 관절(Keypoint) 정의
# ==========================================
# AI-HUB XML 데이터에 등장하는 명칭 순서대로 고정합니다.
# 이 순서가 바뀌면 AI가 팔과 다리를 헷갈리게 됩니다.
KEYPOINT_ORDER = [
    "Center head",   # 0: 머리
    "Neck base",     # 1: 목
    "Spine chest",   # 2: 가슴
    "Spine naval",   # 3: 배꼽(척추)
    "Pelvis",        # 4: 골반
    "Right shoulder",# 5: 우측 어깨
    "Right elbow",   # 6: 우측 팔꿈치
    "Right hand",    # 7: 우측 손목
    "Left shoulder", # 8: 좌측 어깨
    "Left elbow",    # 9: 좌측 팔꿈치
    "Left hand",     # 10: 좌측 손목
    "Right hip",     # 11: 우측 엉덩이
    "Right knee",    # 12: 우측 무릎
    "Right foot",    # 13: 우측 발목
    "Left hip",      # 14: 좌측 엉덩이
    "Left knee",     # 15: 좌측 무릎
    "Left foot"      # 16: 좌측 발목
]

# ==========================================
# 2. 시각화용 뼈대 연결 정보 (SKELETON)
# ==========================================
# play.py에서 사람 몸 위에 선을 그릴 때 사용합니다.
# 예: (0, 1)은 "Center head"와 "Neck base"를 연결하라는 뜻입니다.
SKELETON_EDGES = [
    (0, 1),  # 머리 - 목
    (1, 2),  # 목 - 가슴
    (2, 3),  # 가슴 - 배꼽
    (3, 4),  # 배꼽 - 골반
    (1, 5),  # 목 - 우측 어깨
    (5, 6),  # 우측 어깨 - 우측 팔꿈치
    (6, 7),  # 우측 팔꿈치 - 우측 손
    (1, 8),  # 목 - 좌측 어깨
    (8, 9),  # 좌측 어깨 - 좌측 팔꿈치
    (9, 10), # 좌측 팔꿈치 - 좌측 손
    (4, 11), # 골반 - 우측 엉덩이
    (11, 12),# 우측 엉덩이 - 우측 무릎
    (12, 13),# 우측 무릎 - 우측 발
    (4, 14), # 골반 - 좌측 엉덩이
    (14, 15),# 좌측 엉덩이 - 좌측 무릎
    (15, 16) # 좌측 무릎 - 좌측 발
]

# ==========================================
# 3. 행동 라벨 매핑 (학습용)
# ==========================================
# XML 파일의 action 이름(영어)을 숫자 ID로 변환합니다.
# _start, _end 같은 접미사는 data_loader에서 처리하므로 여기선 핵심 키워드만 정의합니다.
LABEL_MAP = {
    "theft": 0,            # 절도
    "assault": 1,          # 폭행
    "fight": 1,            # 싸움 (폭행과 동일 클래스 처리)
    "fall": 2,             # 전도 (넘어짐)
    "broken": 3,           # 파손
    "fire": 4,             # 방화
    "smoke": 5,            # 흡연
    "abandon": 6,          # 유기
    "weak pedestrian": 7,  # 이동약자 (보행자)
    "wheelchair": 7,       # 휠체어 (이동약자 통합)
    "crutches": 7,         # 목발 (이동약자 통합)
    "cane": 7              # 지팡이 (이동약자 통합)
}

# ==========================================
# 4. 행동 라벨 역매핑 (화면 표시용)
# ==========================================
# play.py에서 모델이 내뱉은 숫자(0~7)를 한글로 보여줄 때 씁니다.
ID_TO_KOREAN = {
    0: "절도 감지 (Theft)",
    1: "폭행 감지 (Assault)",
    2: "전도 감지 (Fall)",
    3: "기물 파손 (Broken)",
    4: "방화 시도 (Fire)",
    5: "흡연 감지 (Smoke)",
    6: "유기 감지 (Abandon)",
    7: "이동 약자 (Weak Pedestrian)"
}

# ==========================================
# 5. 공통 함수
# ==========================================
def get_device():
    """GPU(CUDA) 사용 가능하면 GPU를, 아니면 CPU를 반환"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

class UnifiedCvatParser:
    """
    8가지 이상행동(전도, 유기, 절도, 폭행, 교통약자 등)의
    XML 데이터를 통합하여 파싱하는 클래스
    """
    def __init__(self, xml_path):
        self.xml_path = xml_path
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XML file not found: {xml_path}")
            
        self.tree = ET.parse(xml_path)
        self.root = self.tree.getroot()
        
        # 데이터 구조: { frame_num: { 'boxes': [], 'skeletons': {} } }
        self.parsed_data = defaultdict(lambda: {'boxes': [], 'skeletons': defaultdict(dict)})

    def parse(self):
        for track in self.root.findall('track'):
            label = track.get('label')
            source_id = track.get('id')

            # 1. Box 처리 (교통약자, 물체, 일반 행동)
            for box in track.findall('box'):
                frame = int(box.get('frame'))
                attributes = self._parse_attributes(box)
                obj_id = attributes.get('ID', source_id)

                box_data = {
                    'label': label,
                    'bbox': [
                        float(box.get('xtl')), float(box.get('ytl')),
                        float(box.get('xbr')), float(box.get('ybr'))
                    ],
                    'attributes': attributes,
                    'track_id': obj_id 
                }
                self.parsed_data[frame]['boxes'].append(box_data)

            # 2. Points 처리 (스켈레톤: 전도, 폭행 등)
            for points in track.findall('points'):
                frame = int(points.get('frame'))
                attributes = self._parse_attributes(points)
                person_id = attributes.get('ID', source_id)
                
                coords = points.get('points').split(',')
                if len(coords) == 2:
                    x, y = float(coords[0]), float(coords[1])
                    self.parsed_data[frame]['skeletons'][person_id][label] = (x, y)

        return dict(self.parsed_data)

    def _parse_attributes(self, element):
        attrs = {}
        for attr in element.findall('attribute'):
            attrs[attr.get('name')] = attr.text
        return attrs