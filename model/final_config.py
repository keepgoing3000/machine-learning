# final_config.py

# ==============================================================
# [전략] 7가지 이상행동 분류 (Normal 제외)
# [환경] 3 FPS 영상, 윈도우 크기 20프레임 (약 7초)
# ==============================================================

# 0. 커스텀 모듈 임포트
custom_imports = dict(imports=['projects.ctrgcn.models'])

# 1. 사용자 데이터셋 경로 설정 (경로 확인 필수!)
train_ann_file = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더 (4)\8,1,1\train.pkl"
val_ann_file   = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더 (4)\8,1,1\val.pkl"
test_ann_file  = r"C:\Users\jhyeo\OneDrive\바탕 화면\새 폴더 (4)\8,1,1\test.pkl"

# 2. 모델 설정
model = dict(
    type='RecognizerGCN',
    backbone=dict(
        type='CTRGCN',
        graph_cfg=dict(layout='coco', mode='spatial'), 
        num_person=5,
    ),
    cls_head=dict(
        type='GCNHead',
        # [핵심] 0(전도) ~ 6(폭행) 총 7개 클래스
        num_classes=7,  
        in_channels=256,
        loss_cls=dict(
            type='CrossEntropyLoss', 
            loss_weight=1.0,
            # [핵심] 이제 데이터 불균형이 해결되었으므로 가중치 제거 (None)
            class_weight=None 
        )
    )
)

dataset_type = 'PoseDataset'

# 3. 데이터 파이프라인
# pkl 만들 때 짧은 영상도 살려냈으므로, 
# UniformSampleFrames가 짧은 건 늘리고 긴 건 줄여서 20프레임으로 딱 맞춰줍니다.
train_pipeline = [
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='UniformSampleFrames', clip_len=20), 
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=5),
    dict(type='PackActionInputs')
]

val_pipeline = [
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='UniformSampleFrames', clip_len=20, num_clips=1, test_mode=True),
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=5),
    dict(type='PackActionInputs')
]

test_pipeline = [
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='UniformSampleFrames', clip_len=20, num_clips=10, test_mode=True),
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=5),
    dict(type='PackActionInputs')
]

# 4. 데이터 로더
train_dataloader = dict(
    batch_size=16,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='RepeatDataset',
        times=5,
        dataset=dict(
            type=dataset_type,
            ann_file=train_ann_file,
            pipeline=train_pipeline,
        )
    )
)

val_dataloader = dict(
    batch_size=16,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=val_ann_file,
        pipeline=val_pipeline,
        test_mode=True
    )
)

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        ann_file=test_ann_file,
        pipeline=test_pipeline,
        test_mode=True
    )
)

# 5. 평가 설정
val_evaluator = [dict(type='AccMetric')]
test_evaluator = val_evaluator

train_cfg = dict(
    type='EpochBasedTrainLoop', 
    max_epochs=80, 
    val_begin=1, 
    val_interval=1
)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 6. Optimizer & Scheduler
param_scheduler = [
    dict(
        type='CosineAnnealingLR',
        eta_min=0,
        T_max=80,
        by_epoch=True,
        convert_to_iter_based=True
    )
]

optim_wrapper = dict(
    optimizer=dict(
        type='SGD', 
        lr=0.05, 
        momentum=0.9, 
        weight_decay=0.0005, 
        nesterov=True
    )
)

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=3, save_best='auto', rule='greater'),
    logger=dict(type='LoggerHook', interval=10),            
    param_scheduler=dict(type='ParamSchedulerHook'),        
    timer=dict(type='IterTimerHook'),                       
    sampler_seed=dict(type='DistSamplerSeedHook'),          
)

auto_scale_lr = dict(enable=False, base_batch_size=128)
default_scope = 'mmaction'
env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
log_level = 'INFO'
load_from = None
resume = False