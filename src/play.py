import cv2
import mediapipe as mp
import numpy as np
import torch
from inference import BehaviorAnalyzer
from utils import SKELETON_EDGES, ID_TO_KOREAN

# 경로 (사용자님 경로 유지)
VIDEO_PATH = r"C:\aihub_data\datasets\Validation\source data\VS_4.smoking\C_3_10_38_BU_SMB_09-02_17-07-45_CB_RGB_DF2_F3.mp4"

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

analyzer = BehaviorAnalyzer(model_path="behavior_mlp_model.pth")

# [핵심 수정] MediaPipe 좌표를 AI-HUB 포맷으로 바꾸고 + 중심 보정(Centering)까지 수행
def extract_keypoints(landmarks, width, height):
    ps = {}
    for i, lm in enumerate(landmarks):
        cx, cy = lm.x * width, lm.y * height
        ps[i] = np.array([cx, cy])

    head = ps[0] 
    neck = (ps[11] + ps[12]) / 2
    pelvis = (ps[23] + ps[24]) / 2
    spine_chest = neck + (pelvis - neck) * (1/3)
    spine_naval = neck + (pelvis - neck) * (2/3)

    keypoints_dict = {
        "Center head": head, "Neck base": neck,
        "Spine chest": spine_chest, "Spine naval": spine_naval, "Pelvis": pelvis,
        "Right shoulder": ps[12], "Right elbow": ps[14], "Right hand": ps[16],
        "Left shoulder":  ps[11], "Left elbow":  ps[13], "Left hand":  ps[15],
        "Right hip":      ps[24], "Right knee":  ps[26], "Right foot": ps[28],
        "Left hip":       ps[23], "Left knee":   ps[25], "Left foot":  ps[27]
    }

    from utils import KEYPOINT_ORDER
    flat_list = []
    coords_dict = {} 
    
    # 여기서 골반 좌표를 미리 빼줍니다.
    # (학습 때 Pelvis를 (0,0)으로 만들었으므로 여기서도 똑같이 해야 함)
    center_x, center_y = pelvis[0], pelvis[1]

    for i, name in enumerate(KEYPOINT_ORDER):
        pt = keypoints_dict[name]
        
        # 1. AI에게 줄 데이터: 상대 좌표 (내 몸 중심 기준)
        rel_x = pt[0] - center_x
        rel_y = pt[1] - center_y
        flat_list.extend([rel_x, rel_y]) 
        
        # 2. 화면에 그릴 데이터: 절대 좌표 (그대로 유지)
        coords_dict[i] = (int(pt[0]), int(pt[1]))
        
    return flat_list, coords_dict

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("❌ 동영상을 열 수 없습니다.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 30
    delay = int(1000 / fps)
    
    print(f"▶️ 영상 분석 시작 (FPS: {fps:.2f})")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        h, w, _ = frame.shape
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            # 1. 좌표 변환 (중심 보정 포함)
            input_vector, coords = extract_keypoints(results.pose_landmarks.landmark, w, h)
            
            # 2. AI 행동 예측 (폭행 임계값 92% 적용됨)
            action_name, confidence = analyzer.predict(input_vector, default_threshold=0.75)
            
            # 3. 그리기
            for start_idx, end_idx in SKELETON_EDGES:
                if start_idx in coords and end_idx in coords:
                    cv2.line(frame, coords[start_idx], coords[end_idx], (0, 255, 0), 2)
            for idx, pt in coords.items():
                cv2.circle(frame, pt, 4, (0, 0, 255), -1)

            is_danger = "Normal" not in action_name and "Pedestrian" not in action_name
            color = (0, 0, 255) if is_danger else (0, 255, 0)
            
            cv2.rectangle(frame, (50, 50), (300, 80), (50, 50, 50), -1)
            fill_width = int(250 * (confidence / 100))
            cv2.rectangle(frame, (50, 50), (50 + fill_width, 80), color, -1)
            
            text = f"{action_name} ({confidence:.1f}%)"
            cv2.putText(frame, text, (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            print(f"\r[분석] {text}   ", end="")

        cv2.imshow('AI Stranger Detector', frame)
        if cv2.waitKey(delay) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()