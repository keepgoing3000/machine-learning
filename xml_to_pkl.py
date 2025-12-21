import os, cv2, pickle, re, glob
import numpy as np
import xml.etree.ElementTree as ET
from ultralytics import YOLO
from tqdm import tqdm

# ==========================================
# 1. 설정
# ==========================================
DATASET_ROOT = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더"
OUTPUT_DIR = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더 (4)\8,1,1"
YOLO_PATH = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더 (4)\8,1,1\yolov8l-pose.pt"

CLASS_MAP = {'7':0, '8':1, '9':2, '10':3, '11':4, '12':5, '13':6}

# [수정] 3 -> 2 (최소한의 움직임 조건)
# "YOLO가 사람을 적어도 2번은 봤어야 동작으로 인정하겠다"는 뜻
MIN_LEN = 2

# ==========================================
# 2. 함수들 (이전과 동일, 핵심만 유지)
# ==========================================
def find_video(xml_path, root):
    base = os.path.splitext(os.path.basename(xml_path))[0]
    for ext in ['*.mp4', '*.MP4']:
        found = glob.glob(os.path.join(root, "**", ext.replace('*', base)), recursive=True)
        if found: return found[0]
    return None

def get_xml_gt(xml_path):
    try:
        root = ET.parse(xml_path).getroot()
        best_track = max(root.findall('track'), key=lambda t: len(t.findall('box'))+len(t.findall('points')), default=None)
        if best_track is None: return {}
        
        gt = {}
        for child in best_track:
            f = int(child.get('frame', -1))
            if f == -1: continue
            pts = child.get('points')
            if pts:
                v = [float(x) for x in re.split(r'[;,\s]+', pts.strip()) if x]
                gt[f] = (np.mean(v[0::2]), np.mean(v[1::2]))
            elif child.tag == 'box':
                gt[f] = ((float(child.get('xtl'))+float(child.get('xbr')))/2, (float(child.get('ytl'))+float(child.get('ybr')))/2)
        return gt
    except: return {}

def extract_yolo_robust(vid_path, gt_map, model):
    cap = cv2.VideoCapture(vid_path)
    tot_f = int(cap.get(7))
    w, h = int(cap.get(3)), int(cap.get(4))
    data = np.zeros((1, tot_f, 17, 3), dtype=np.float32)
    
    res = model.track(vid_path, stream=True, verbose=False, persist=True, tracker="botsort.yaml")
    
    for t, r in enumerate(res):
        if t >= tot_f: break
        if r.boxes is None or r.keypoints is None: continue
        
        boxes, kpts = r.boxes.xywh.cpu().numpy(), r.keypoints.data.cpu().numpy()
        if len(boxes) == 0: continue

        gt_pt = gt_map.get(t)
        best_i = -1
        
        if gt_pt:
            best_i = np.argmin([np.sqrt((bx[0]-gt_pt[0])**2 + (bx[1]-gt_pt[1])**2) for bx in boxes])
        else:
            best_i = np.argmax(r.boxes.conf.cpu().numpy()) if r.boxes.conf is not None else 0

        if best_i != -1: data[0, t] = kpts[best_i]
            
    cap.release()
    return data, (w, h), tot_f

# ==========================================
# 3. 메인 실행
# ==========================================
def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    model = YOLO(YOLO_PATH)
    
    for split in ['Train', 'Val', 'Test']:
        save_p = os.path.join(OUTPUT_DIR, f"{split.lower()}.pkl")
        if os.path.exists(save_p): continue
        
        files = glob.glob(os.path.join(DATASET_ROOT, split, '**', '*.xml'), recursive=True)
        anno = []
        
        for xf in tqdm(files, desc=split):
            try:
                fname = os.path.basename(xf)
                match = re.search(r'C_3_(\d+)_', fname)
                if not match or match.group(1) not in CLASS_MAP: continue
                
                vf = find_video(xf, DATASET_ROOT)
                if vf is None: continue 
                
                gt_map = get_xml_gt(xf)
                skel, shp, tot = extract_yolo_robust(vf, gt_map, model)
                
                frames = sorted(gt_map.keys())
                if not frames: s, e = 0, tot-1
                else: s, e = frames[0], min(frames[-1], tot-1)
                
                if s >= e: continue
                clip = skel[:, s:e+1]
                
                # [수정] 진짜 최소한의 조건 (데이터가 2프레임 이상 존재하는가?)
                # 이것조차 없으면(0 또는 1) 모델이 에러남
                if np.sum(clip[0, :, :, 2] > 0) < MIN_LEN: continue
                
                # 저장 (5명 포맷 맞춤)
                final_kpt = np.zeros((5, clip.shape[1], 17, 2), dtype=np.float32)
                final_scr = np.zeros((5, clip.shape[1], 17), dtype=np.float32)
                final_kpt[0], final_scr[0] = clip[0, ..., :2], clip[0, ..., 2]

                anno.append({
                    'frame_dir': f"{fname}_abn", 'img_shape': shp, 'original_shape': shp,
                    'total_frames': clip.shape[1], 'label': CLASS_MAP[match.group(1)],
                    'keypoint': final_kpt, 'keypoint_score': final_scr
                })
            except: continue

        if anno:
            with open(save_p, 'wb') as f: pickle.dump(anno, f)
            print(f"✅ {split}: {len(anno)}개 저장")

if __name__ == '__main__':
    main()