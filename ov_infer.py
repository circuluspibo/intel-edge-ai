import cv2
import numpy as np
import json
import torch
import openvino as ov
import time
from pathlib import Path
from anomalib.deploy import OpenVINOInferencer

# ==========================================
# 0. Hardware Capability Report
# ==========================================
print("\n" + "="*50)
print(" SYSTEM HARDWARE REPORT")
print("="*50)
xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
print(f"[DEBUG] Torch XPU Available: {xpu_available}")
if xpu_available:
    print(f"[DEBUG] XPU Device Name   : {torch.xpu.get_device_name(0)}")

core = ov.Core()
print(f"[DEBUG] OpenVINO Devices  : {core.available_devices}")
print("="*50 + "\n")

class OptimizedNPUInferencer(OpenVINOInferencer):
    def __init__(self, path, device="NPU"):
        super().__init__(path=path, device=device)
        
        model_path = Path(path)
        meta_path = model_path.parent / "metadata.json"
        if not meta_path.exists():
            meta_path = model_path.parents[1] / "metadata.json"

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            print(f"[INFO] Metadata loaded. Threshold: {self.metadata['threshold']['image']:.4f}")
        else:
            self.metadata = {"threshold": {"image": 0.5}}
            print("[WARN] metadata.json NOT found. Using default (0.5)")

    def post_process(self, predictions):
        """
        Anomalib 표준 규격에 맞는 출력만 반환하여 TypeError 방지
        """
        anomaly_map = None
        pred_score_val = None

        for output_obj, val in predictions.items():
            output_name = list(output_obj.names)[0] 
            if "pred_score" in output_name:
                pred_score_val = float(val.flatten()[0])
            elif "anomaly_map" in output_name:
                anomaly_map = val.reshape(1, 256, 256)

        if pred_score_val is None:
            pred_score_val = float(np.max(anomaly_map)) if anomaly_map is not None else 0.0

        threshold = self.metadata.get("threshold", {}).get("image", 0.5)
        pred_label_bool = pred_score_val > threshold

        # 중요: NumpyImageBatch가 인식할 수 있는 표준 키값만 반환합니다.
        return {
            "anomaly_map": anomaly_map,
            "pred_score": np.array([pred_score_val], dtype=np.float32),
            "pred_label": np.array([pred_label_bool], dtype=bool)
        }

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    model_xml = "./ov_results/weights/openvino/model.xml" 
    image_path = "good.png" 

    try:
        inferencer = OptimizedNPUInferencer(path=model_xml, device="NPU")
        print(f"[SUCCESS] Model loaded on NPU")
    except Exception as e:
        print(f"[ERROR] NPU load failed. Falling back to CPU. Reason: {e}")
        inferencer = OptimizedNPUInferencer(path=model_xml, device="CPU")

    if Path(image_path).exists():
        frame = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_input = cv2.resize(img_rgb, (256, 256))

        # --- Inference Time Measurement ---
        start_time = time.perf_counter()
        prediction = inferencer.predict(image=img_input)
        end_time = time.perf_counter()
        
        inference_ms = (end_time - start_time) * 1000
        fps = 1.0 / (end_time - start_time)

        # --- Calculate Anomaly Percentage (Outside post_process to avoid error) ---
        raw_score = prediction.pred_score[0]
        threshold = inferencer.metadata['threshold']['image']
        is_anomaly = prediction.pred_label[0]

        if not is_anomaly:
            # 정상이면 0 ~ 50% 사이로 매핑
            # (점수가 0에 가까울수록 0%, threshold에 가까울수록 50%)
            anomaly_pct = (raw_score / threshold) * 50
        else:
            # 불량이면 50 ~ 100% 사이로 매핑
            # 로그 스케일을 적용하여 점수가 매우 커져도 100%에 부드럽게 수렴하도록 함
            # 69.54 같은 큰 점수도 자연스럽게 처리됩니다.
            diff_ratio = (raw_score - threshold) / threshold
            # 로그 함수를 사용하여 점수 증가에 따른 퍼센트 상승폭을 완화
            anomaly_pct = 50 + (np.arctan(diff_ratio) / (np.pi / 2)) * 50

        anomaly_pct = min(max(anomaly_pct, 0.0), 100.0)

        # --- Print Result Summary ---
        print("\n" + "X"*50)
        print(f" {'INFERENCE SUMMARY':^48}")
        print("-" * 50)
        print(f" INPUT IMAGE      : {image_path}")
        print(f" INFERENCE TIME   : {inference_ms:.2f} ms ({fps:.1f} FPS)")
        print(f" RAW SCORE        : {raw_score:.4f}")
        print(f" THRESHOLD        : {threshold:.4f}")
        print(f" ANOMALY PROB.    : {anomaly_pct:.2f} %")
        
        status = 'ANOMALY' if is_anomaly else 'NORMAL'
        print(f" FINAL STATUS     : {status}")
        print("X"*50 + "\n")

        # Save Visualization
        if prediction.anomaly_map is not None:
            amap = prediction.anomaly_map[0]
            heatmap = ((amap - amap.min()) / (amap.max() - amap.min() + 1e-8) * 255).astype(np.uint8)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            cv2.imwrite("result_heatmap.png", heatmap)
            print(f"[INFO] Heatmap visualization saved to: result_heatmap.png")
    else:
        print(f"[ERROR] Image not found: {image_path}")