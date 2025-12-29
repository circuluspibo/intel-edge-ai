# ===============================
# 0. 기본 확인 (torch XPU)
# ===============================
import torch
print("[DEBUG] torch.xpu.is_available():", torch.xpu.is_available())
print("[DEBUG] torch.xpu.device_count():", torch.xpu.device_count())
print("[DEBUG] torch current device:", torch.xpu.current_device())
print("[DEBUG] torch xpu device name:",torch.xpu.get_device_name(torch.xpu.current_device()))

# ===============================
# 1. anomalib imports
# ===============================
from anomalib.data import MVTecAD
from anomalib.deploy import ExportType
from anomalib.engine import Engine
from anomalib.models import Patchcore
from pathlib import Path
import openvino as ov
import json
import torch
from anomalib.engine import SingleXPUStrategy, XPUAccelerator

# ===============================
# 2. Debug용 PatchCore 모델
# ===============================
class DebugPatchCore(Patchcore):
    def on_train_start(self):
        print("\n[DEBUG] on_train_start")

        # 모델 파라미터 디바이스
        try:
            p = next(self.parameters())
            print("[DEBUG] Model parameter device:", p.device)
        except StopIteration:
            print("[DEBUG] Model has no parameters")

        # backbone 디바이스
        if hasattr(self, "backbone"):
            try:
                bp = next(self.backbone.parameters())
                print("[DEBUG] Backbone parameter device:", bp.device)
            except Exception as e:
                print("[DEBUG] Backbone device check failed:", e)

        # torch 기준 현재 디바이스
        print("[DEBUG] torch current device:", torch.xpu.current_device())
        print("[DEBUG] torch xpu device name:",
              torch.xpu.get_device_name(torch.xpu.current_device()))


import os
import torch
import torch.onnx
from functools import wraps
from anomalib.data import MVTecAD
from anomalib.engine import Engine, SingleXPUStrategy, XPUAccelerator
from anomalib.models import Patchcore
from anomalib.deploy import ExportType, CompressionType

# ==========================================================
# [PATCH] PyTorch 2.4+ ONNX Export 에러 해결을 위한 래핑
# ==========================================================
original_onnx_export = torch.onnx.export

@wraps(original_onnx_export)
def patched_onnx_export(*args, **kwargs):
    # 최신 PyTorch에서 문제를 일으키는 dynamic_axes 인자를 제거
    if "dynamic_axes" in kwargs:
        del kwargs["dynamic_axes"]
    return original_onnx_export(*args, **kwargs)

# torch.onnx.export 함수를 패치된 함수로 교체
torch.onnx.export = patched_onnx_export


# ==========================================================
# 1. 데이터셋 및 모델 준비
# ==========================================================
datamodule = MVTecAD(
    root="./mvtec_anomaly_detection",
    category="bottle",
    #image_size=(224, 224),   # <--- 모델 input_size와 일치하도록 256에서 224로 변경
    train_batch_size=32,     # 학습 속도를 위해 유지
    eval_batch_size=1,       # <--- 중요: 양자화(PTQ) 시 Static Shape [1,3,224,224]에 맞추기 위해 1로 설정
)

model = Patchcore(num_neighbors=6)

# ==========================================================
# 2. 엔진 설정 및 학습
# ==========================================================
engine = Engine(
    max_epochs=1,
    accelerator=XPUAccelerator(),
    strategy=SingleXPUStrategy(),
    devices=1,
)

# 학습 실행
engine.fit(datamodule=datamodule, model=model)
# 테스트 실행 (임계값 계산을 위해 필요)
engine.test(datamodule=datamodule, model=model)

# ==========================================================
# 3. [핵심] Data-Dependent Guard 에러 해결을 위한 모델 수정
# ==========================================================
print("[INFO] Patching model to bypass data-dependent guards...")

image_threshold = 0.5
pixel_threshold = 0.5

if hasattr(model, "image_threshold"):
    image_threshold = float(model.image_threshold.value.cpu().numpy())
if hasattr(model, "pixel_threshold"):
    pixel_threshold = float(model.pixel_threshold.value.cpu().numpy())

# 3. 모델 패치 및 익스포트
model.eval()
model.post_processor = None
# ==========================================================
# 3. 공식 engine.export 실행 (INT8 PTQ 포함)
# ==========================================================
# 패치 덕분에 이제 RuntimeError 없이 동작합니다.
export_dir = './ov_results'

engine.export(
    model=model,
    export_root = export_dir,
    export_type=ExportType.OPENVINO,
    compression_type=CompressionType.INT8_PTQ,
    datamodule=datamodule,
    input_size=(256, 256)
)

metadata = {
    "model_config": {
        "input_size": [256, 256],
        "normalization": "imagenet",
    },
    "threshold": {
        "image": image_threshold,
        "pixel": pixel_threshold,
    },
    "model_name": "patchcore",
    "project_path": str(export_dir),
}

metadata_path =  f"{export_dir}/metadata.json"
with open(metadata_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=4)

print(f"[SUCCESS] Metadata manually saved to: {metadata_path}")

print("\n[SUCCESS] 공식 engine.export가 성공적으로 완료되었습니다.")