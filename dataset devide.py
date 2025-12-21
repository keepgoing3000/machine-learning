import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# =========================================================
# [설정] 데이터가 있는 최상위 폴더 경로를 수정하세요
# '01-1.정식개방데이터' 폴더가 있는 경로를 적어주세요.
# =========================================================
SOURCE_ROOT = r"C:\Users\jhyeo\OneDrive\바탕 화면\238-2.실내(편의점, 매장) 사람 이상행동 데이터\01-1.정식개방데이터\dataset"

# 결과물이 저장될 폴더 이름
DEST_ROOT = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더"

# 분할 비율 설정 (합계 1.0)
RATIO_TRAIN = 0.8
RATIO_VAL = 0.1
RATIO_TEST = 0.1
# =========================================================

def split_and_copy_separate():
    # 1. 경로 설정
    source_path = Path(SOURCE_ROOT)
    video_root = source_path / "01.원천데이터"
    label_root = source_path / "02.라벨링데이터"
    
    if not video_root.exists() or not label_root.exists():
        print("❌ 오류: '01.원천데이터' 또는 '02.라벨링데이터' 폴더를 찾을 수 없습니다.")
        return

    # 2. 파일 수집 (행동 클래스별로 정리)
    videos_by_class = defaultdict(list)
    print("📂 데이터 스캔 중...")
    
    for class_folder in video_root.iterdir():
        if class_folder.is_dir():
            parts = class_folder.name.split('_')
            if len(parts) >= 3:
                short_class_name = parts[-1] # 예: 07.전도
                for video_file in class_folder.glob("*.mp4"):
                    videos_by_class[short_class_name].append(video_file)

    # 3. 분할 및 복사 시작
    total_copied = 0
    
    for class_name, video_list in videos_by_class.items():
        total_files = len(video_list)
        print(f"➡️  [{class_name}] 처리 중... (총 {total_files}개 파일)")
        
        # 섞기
        random.shuffle(video_list)
        
        # 개수 계산
        train_end = int(total_files * RATIO_TRAIN)
        val_end = int(total_files * (RATIO_TRAIN + RATIO_VAL))
        
        splits = {
            "train": video_list[:train_end],
            "val": video_list[train_end:val_end],
            "test": video_list[val_end:]
        }
        
        # 복사 수행
        for split_type, files in splits.items():
            # 저장 경로 설정 (source와 label 분리)
            # 예: ./Split_Dataset/train/source/07.전도
            save_video_dir = Path(DEST_ROOT) / split_type / "source" / class_name
            # 예: ./Split_Dataset/train/label/07.전도
            save_label_dir = Path(DEST_ROOT) / split_type / "label" / class_name
            
            save_video_dir.mkdir(parents=True, exist_ok=True)
            save_label_dir.mkdir(parents=True, exist_ok=True)
            
            for video_path in files:
                file_stem = video_path.stem 
                
                # 1) 영상 파일 복사 (.mp4) -> source 폴더로
                shutil.copy2(video_path, save_video_dir / video_path.name)
                
                # 2) 라벨 파일 찾기 및 복사 (.xml) -> label 폴더로
                video_folder_name = video_path.parent.name
                label_folder_name = video_folder_name.replace("TS_", "TL_")
                
                expected_xml_path = label_root / label_folder_name / f"{file_stem}.xml"
                
                if expected_xml_path.exists():
                    shutil.copy2(expected_xml_path, save_label_dir / f"{file_stem}.xml")
                    total_copied += 1
                else:
                    print(f"⚠️  경고: XML 라벨 파일 없음 - {file_stem}")

    print(f"\n✅ 작업 완료! 총 {total_copied}쌍 이동됨.")
    print(f"폴더 확인: {os.path.abspath(DEST_ROOT)}")

if __name__ == "__main__":
    split_and_copy_separate()