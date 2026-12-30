from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
POSE_CACHE_DIR = DATA_DIR / "poses"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


@dataclass
class PipelineConfig:
    # Stage 1: Pose + Tracking
    pose_model: str = "yolo11n-pose.onnx"
    det_conf: float = 0.25
    imgsz: int = 320
    target_fps: float = 6.0  # Subsample high-FPS CCTV streams to 6 FPS (real-time on CPU)

    # Stage 1: Temporal Theft Classifier
    window_size: int = 18  # 3 seconds @ 6 FPS
    window_stride: int = 3
    min_track_frames: int = 10
    stage1_threshold: float = 0.28
    onnx_model_path: Path = MODELS_DIR / "dcsass_posenet.onnx"
    pt_model_path: Path = MODELS_DIR / "dcsass_posenet.pt"

    # Stage 1: Person-Cropped VadCLIP v2 Semantic Anomaly Gate (trained on DCSASS + Omarelg, 0 tokens)
    vadclip_onnx_path: Path = MODELS_DIR / "vadclip_v2_person.onnx"
    vadclip_threshold: float = 0.250

    # Stage 2: Token-Optimized VLM Verifier
    vlm_backend: str = "gemini"  # "gemini" | "ollama" | "openai_compat" | "mock" | "disabled"
    vlm_model: str = ""  # Empty = read VLM_MODEL from .env (default gemini-2.5-flash)
    vlm_endpoint: str = "http://localhost:11434/api/chat"
    vlm_grid_size: int = 512  # Single 512x512 (or 256x256 fast-tier) 2x2 contact sheet
    vlm_num_frames: int = 4
    vlm_crop_padding: float = 0.25
    vlm_cooldown_sec: float = 30.0
    vlm_max_output_tokens: int = 105
    vlm_confirm_threshold: float = 0.60
    vlm_high_conf_bypass: float = 0.996  # Sustained score >= 0.996 auto-confirms locally (0 tokens)

    # Output & Evidence
    save_evidence_clips: bool = True
    pre_alert_sec: float = 3.0
    post_alert_sec: float = 2.0
    roi_polygons: dict = field(default_factory=dict)  # Optional per-camera {"shelf": [...], "pos": [...]}
