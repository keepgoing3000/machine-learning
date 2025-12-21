import cv2
import numpy as np
import torch
import os
import re
import xml.etree.ElementTree as ET
from collections import deque
from ultralytics import YOLO
from mmengine.config import Config
from mmengine.dataset import Compose, pseudo_collate
from mmaction.apis import init_recognizer
from PIL import Image, ImageDraw, ImageFont

# ======================================================
# [1] 설정
# ======================================================
CONFIG_FILE = r"C:\Users\jhyeo\mmaction2\projects\ctrgcn\configs\final_config.py"
CHECKPOINT_FILE = r"C:\Users\jhyeo\mmaction2\work_dirs\final_config\best_acc_top1_epoch_44.pth" # Epoch 확인 필수
YOLO_PATH = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더 (4)\8,1,1\yolov8l-pose.pt"

VIDEO_PATH = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더\train\source\12.절도\C_3_12_49_BU_DYB_10-17_13-47-59_CE_RGB_DF2_M3.mp4"
XML_PATH   = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더\train\label\12.절도\C_3_12_49_BU_DYB_10-17_13-47-59_CE_RGB_DF2_M3.xml"

CLASSES = {
    0: 'Falling (전도)', 1: 'Vandalism (파손)', 2: 'Arson (방화)',
    3: 'Smoking (흡연)', 4: 'Abandonment (유기)', 5: 'Theft (절도)', 6: 'Assault (폭행)',
}

WINDOW_SIZE = 20
MAX_PERSON = 5
NUM_JOINTS = 17

# ======================================================
# [2] 좌표 지도 파싱 (구간 필터링 기능은 제거됨)
# ======================================================
def get_xml_gt_map(xml_path):
    """
    XML에서 '시간별 주인공의 위치(x,y)' 정보만 가져옵니다.
    """
    if not os.path.exists(xml_path): return {}
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # 데이터가 가장 많은 트랙 찾기
        best_track = max(root.findall('track'), key=lambda t: len(t.findall('box'))+len(t.findall('points')), default=None)
        if best_track is None: return {}
        
        gt_dict = {}
        for child in best_track:
            f = int(child.get('frame', -1))
            if f == -1: continue
            
            cx, cy = 0, 0
            found = False
            pts = child.get('points')
            if pts:
                raw = re.split(r'[;,\s]+', pts.strip())
                vals = [float(x) for x in raw if x]
                xs, ys = vals[0::2], vals[1::2]
                cx, cy = np.mean(xs), np.mean(ys)
                found = True
            elif child.tag == 'box':
                cx = (float(child.get('xtl'))+float(child.get('xbr')))/2
                cy = (float(child.get('ytl'))+float(child.get('ybr')))/2
                found = True
            
            if found: gt_dict[f] = (cx, cy)
            
        return gt_dict
    except:
        return {}

# ======================================================
# [3] 유틸리티
# ======================================================
def put_text_korean(img, text, position, font_size=30, color=(0, 255, 0)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font_path = "malgun.ttf"
    if os.path.exists(r"C:\Windows\Fonts\malgun.ttf"): font_path = r"C:\Windows\Fonts\malgun.ttf"
    try: font = ImageFont.truetype(font_path, font_size)
    except: font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def predict_current_window(model, cfg, buffer, img_shape):
    data_np = np.array(buffer, dtype=np.float32) 
    data_np = data_np.transpose(1, 0, 2, 3) # (M, T, J, C)
    
    fake_anno = dict(frame_dir='demo', img_shape=img_shape, original_shape=img_shape,
                     total_frames=WINDOW_SIZE, label=-1, 
                     keypoint=data_np[..., :2], keypoint_score=data_np[..., 2])
    data = Compose(cfg.test_pipeline)(fake_anno)
    data = pseudo_collate([data])
    with torch.no_grad(): result = model.test_step(data)[0]
    return result.pred_score.cpu().numpy()

# ======================================================
# [4] 메인 루프
# ======================================================
def main():
    print("🔄 모델 로딩 중...")
    cfg = Config.fromfile(CONFIG_FILE)
    model = init_recognizer(cfg, CHECKPOINT_FILE, device='cuda:0')
    yolo = YOLO(YOLO_PATH)
    
    # 정답 좌표 지도 (주인공 추적용)
    gt_map = get_xml_gt_map(XML_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    width, height = int(cap.get(3)), int(cap.get(4))
    
    frame_buffer = deque(maxlen=WINDOW_SIZE)
    frame_idx = 0

    print("🚀 전체 구간 예측 시작!")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        
        # 1. YOLO 트래킹
        results = yolo.track(frame, persist=True, verbose=False, tracker="botsort.yaml")
        annotated_frame = results[0].plot()
        
        # 2. 주인공 찾기 및 데이터 추출
        gt_pt = gt_map.get(frame_idx)
        current_kpts = np.zeros((MAX_PERSON, NUM_JOINTS, 3), dtype=np.float32)
        
        if results[0].boxes is not None and results[0].keypoints is not None:
            boxes = results[0].boxes.xywh.cpu().numpy()
            kpts = results[0].keypoints.data.cpu().numpy()
            
            best_i = -1
            if gt_pt is not None:
                # XML 정답 좌표와 가까운 사람
                dists = [np.sqrt((bx[0]-gt_pt[0])**2 + (bx[1]-gt_pt[1])**2) for bx in boxes]
                if dists: best_i = np.argmin(dists)
            else:
                # XML 정보가 없으면 화면 중앙과 가까운 사람 (Fallback)
                dists = [np.sqrt((bx[0]-width/2)**2 + (bx[1]-height/2)**2) for bx in boxes]
                if dists: best_i = np.argmin(dists)
            
            if best_i != -1:
                current_kpts[0] = kpts[best_i]
                # 타겟 표시
                tx, ty = int(boxes[best_i][0]), int(boxes[best_i][1] - boxes[best_i][3]/2)
                cv2.putText(annotated_frame, "Target", (tx, ty-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        frame_buffer.append(current_kpts)

        # 3. 무조건 예측 (버퍼만 찼다면)
        if len(frame_buffer) < WINDOW_SIZE:
            display_text = f"데이터 모으는 중.. {len(frame_buffer)}"
            display_color = (128, 128, 128)
        else:
            scores = predict_current_window(model, cfg, frame_buffer, (height, width))
            pred_idx = np.argmax(scores)
            prob = scores[pred_idx] * 100
            label_name = CLASSES[pred_idx]
            
            # [시각화]
            display_text = f"{label_name} ({prob:.1f}%)"
            
            # 확률이 높으면 빨간색, 낮으면 노란색 등으로 구분 가능
            if prob > 80:
                display_color = (0, 0, 255) # 빨강 (확실)
            else:
                display_color = (0, 255, 255) # 노랑 (불확실)

        # 4. 그리기
        cv2.rectangle(annotated_frame, (10, 10), (600, 80), (0, 0, 0), -1)
        annotated_frame = put_text_korean(annotated_frame, display_text, (20, 25), 35, display_color)
        
        cv2.imshow("Continuous Detection", annotated_frame)
        if cv2.waitKey(33) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()