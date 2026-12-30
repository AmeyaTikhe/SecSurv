"""Token-optimized Stage 2 VLM verifier (Gemini Flash / Ollama / OpenAI-compat / Mock + High-Conf Bypass)."""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

COMPACT_PROMPT = (
    "Retail CCTV 2x2 chronological sequence (1:SCENE full view -> 2:BEFORE -> 3:DURING -> 4:AFTER). "
    "Evaluate ONLY the person inside the RED box. "
    "RULE 1 (is_staff): If the person is a store employee/shopkeeper (behind a counter, wearing a staff lanyard/uniform, stocking shelves, or on a ladder), set is_staff=true and theft=false. "
    "RULE 2 (NOT theft): Holding, inspecting, or putting merchandise BACK on a shelf openly is NORMAL SHOPPING (theft=false). NEVER flag open holding/browsing as theft! "
    "RULE 3 (theft=true ONLY if clear concealment/disappearance): Compare frames 1-2 vs frames 3-4: "
    "(a) The shopper holds a store item in frames 1-2 and slides/tucks it INSIDE their hoodie pocket, jacket, coat, shirt, or waistband so it disappears by frames 3-4 (type='clothes'); "
    "(b) The shopper places/stuffs a store item into their personal backpack, tote bag, or purse so it disappears (type='bag'); or "
    "(c) Vaulting over a counter or sprinting out (type='grab_run'). "
    'JSON only: {"is_staff":bool,"theft":bool,"type":"none|clothes|bag|grab_run","c":0.0-1.0,"r":"<=12 words"}'
)

EST_VISION_TOKENS_512 = 258
EST_VISION_TOKENS_256 = 85
EST_PROMPT_TOKENS = 28


@dataclass
class VerificationResult:
    verified: bool
    confidence: float
    reason: str
    backend: str
    skipped_cooldown: bool = False
    bypassed_high_conf: bool = False
    est_input_tokens: int = 0
    est_output_tokens: int = 0
    grid_image: Optional[np.ndarray] = None


def crop_person(frame: np.ndarray, bbox: np.ndarray, padding: float = 0.25) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx1 = max(0, int(x1 - bw * padding))
    cy1 = max(0, int(y1 - bh * padding))
    cx2 = min(w, int(x2 + bw * padding))
    cy2 = min(h, int(y2 + bh * padding))
    crop = frame[cy1:cy2, cx1:cx2]
    return frame if crop.size == 0 else crop


def select_distinct_keyframes(crops: List[np.ndarray], target: int = 4) -> List[np.ndarray]:
    """Drop near-duplicate frames using L1 pixel distance so the 2x2 grid captures maximum motion."""
    if len(crops) <= target:
        return crops
    small = [cv2.resize(c, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32) for c in crops]
    chosen = [0]
    while len(chosen) < target:
        best_i, best_d = -1, -1.0
        for i in range(len(crops)):
            if i in chosen:
                continue
            d = min(float(np.mean(np.abs(small[i] - small[j]))) for j in chosen)
            if d > best_d:
                best_d, best_i = d, i
        chosen.append(best_i)
    chosen.sort()
    return [crops[i] for i in chosen]


def build_contact_sheet(
    crops: List[np.ndarray],
    grid_size: int = 512,
    num_frames: int = 4,
    deduplicate: bool = True,
) -> np.ndarray:
    """Stitch 4 distinct keyframes into ONE 2x2 numbered grid (saves ~75-85% vision tokens)."""
    if not crops:
        return np.zeros((grid_size, grid_size, 3), dtype=np.uint8)

    if deduplicate and len(crops) > num_frames:
        selected = select_distinct_keyframes(crops, target=num_frames)
    else:
        idxs = np.linspace(0, len(crops) - 1, num_frames).astype(int)
        selected = [crops[i] for i in idxs]

    tile = grid_size // 2
    canvas = np.zeros((tile * 2, tile * 2, 3), dtype=np.uint8)
    positions = [(0, 0), (0, tile), (tile, 0), (tile, tile)]

    for idx, (img, (r, c)) in enumerate(zip(selected, positions), start=1):
        resized = cv2.resize(img, (tile, tile), interpolation=cv2.INTER_AREA)
        cv2.rectangle(resized, (4, 4), (30, 28), (0, 0, 0), -1)
        cv2.putText(resized, str(idx), (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        canvas[r : r + tile, c : c + tile] = resized
    return canvas


def _encode_jpeg_b64(img: np.ndarray, quality: int = 75) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_json_safe(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    # Extract first {...} block if extra prose exists
    l, r = cleaned.find("{"), cleaned.rfind("}")
    if l != -1 and r != -1 and r > l:
        cleaned = cleaned[l : r + 1]
    return json.loads(cleaned)


class TokenOptimizedVLMVerifier:
    """Verifies Stage 1 theft alerts using adaptive 256/512px grids, cooldowns, and high-conf bypass."""

    def __init__(
        self,
        backend: str = "mock",  # "gemini" | "ollama" | "openai_compat" | "mock" | "disabled"
        model: Optional[str] = None,
        endpoint: str = "http://localhost:11434/api/chat",
        grid_size: int = 512,
        num_frames: int = 4,
        cooldown_sec: float = 30.0,
        max_output_tokens: int = 105,
        confirm_threshold: float = 0.60,
        high_conf_bypass: Optional[float] = None,  # e.g., 0.992 to auto-confirm locally at 0 tokens
    ):
        self.backend = backend
        self.model = model or os.getenv("VLM_MODEL", "gemini-2.5-flash")
        self.endpoint = endpoint
        self.grid_size = grid_size
        self.num_frames = num_frames
        self.cooldown_sec = cooldown_sec
        self.max_output_tokens = max_output_tokens
        self.confirm_threshold = confirm_threshold
        self.high_conf_bypass = high_conf_bypass
        self._last_call_by_track: Dict[int, float] = {}

        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def reset_cooldowns(self) -> None:
        self._last_call_by_track.clear()
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def verify(
        self,
        track_id: int,
        timestamp_sec: float,
        stage1_score: float,
        crops: List[np.ndarray],
        save_grid_path: Optional[Path] = None,
        local_cues: Optional[List[str]] = None,
        grid_override: Optional[np.ndarray] = None,
        force_recheck: bool = False,
    ) -> VerificationResult:
        if self.backend == "disabled":
            return VerificationResult(
                verified=True,
                confidence=stage1_score,
                reason=", ".join(local_cues or ["stage1-only"]),
                backend="disabled",
            )

        last_t = self._last_call_by_track.get(track_id)
        if not force_recheck and last_t is not None and (timestamp_sec - last_t) < self.cooldown_sec:
            return VerificationResult(
                verified=False,
                confidence=stage1_score,
                reason="cooldown-skipped",
                backend=self.backend,
                skipped_cooldown=True,
            )

        self._last_call_by_track[track_id] = timestamp_sec

        # v4 High-Confidence Local Bypass: skip VLM (0 tokens!) when Stage 1 is overwhelmingly certain
        if self.high_conf_bypass is not None and stage1_score >= self.high_conf_bypass:
            cue_str = ", ".join((local_cues or ["sustained_concealment"])[:2])
            return VerificationResult(
                verified=True,
                confidence=stage1_score,
                reason=f"local-bypass({cue_str})",
                backend="local_bypass",
                bypassed_high_conf=True,
                est_input_tokens=0,
                est_output_tokens=0,
            )

        # Adaptive resolution tiering: real Gemini uses 512px + MEDIA_RESOLUTION_MEDIUM (~585 real tokens)
        if self.backend != "gemini" and stage1_score >= 0.90:
            grid_sz = min(256, self.grid_size)
            est_vis_tok = EST_VISION_TOKENS_256
        else:
            grid_sz = self.grid_size
            est_vis_tok = EST_VISION_TOKENS_512

        grid = grid_override if grid_override is not None else build_contact_sheet(
            crops, grid_size=grid_sz, num_frames=self.num_frames, deduplicate=True
        )
        if save_grid_path is not None:
            save_grid_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_grid_path), grid)

        if self.backend == "mock":
            in_tok = est_vis_tok + EST_PROMPT_TOKENS
            out_tok = 16
            self.total_calls += 1
            self.total_input_tokens += in_tok
            self.total_output_tokens += out_tok
            confirmed = stage1_score >= self.confirm_threshold
            return VerificationResult(
                verified=confirmed,
                confidence=stage1_score,
                reason=f"mock-{grid_sz}px" if confirmed else "mock-rejected",
                backend="mock",
                est_input_tokens=in_tok,
                est_output_tokens=out_tok,
                grid_image=grid,
            )

        b64 = _encode_jpeg_b64(grid, quality=85)
        # Single sharp MEDIA_RESOLUTION_MEDIUM call (~820 tokens, still 85-95% fewer tokens than naive!)
        # Avoids LOW-res (64 tok/tile) blindness to disappearing boxes/items in hoodie pockets & bags.
        if self.backend == "gemini":
            parsed, in_tok, out_tok = self._call_remote(b64, media_resolution="MEDIA_RESOLUTION_MEDIUM")
            is_staff = bool(parsed.get("is_staff", False))
            is_theft_raw = bool(parsed.get("theft", False))
            conf = float(parsed.get("c", parsed.get("conf", 0.5)))
            tier_tag = "MED"

            self.total_calls += 1
            self.total_input_tokens += in_tok
            self.total_output_tokens += out_tok
            is_theft = (not is_staff) and is_theft_raw and conf >= 0.55
            ttype = str(parsed.get("type", "none"))
            prefix = f"[{tier_tag}|STAFF]" if is_staff else f"[{tier_tag}|{ttype}]"
            reason = f"{prefix} {str(parsed.get('r', parsed.get('reason', 'verdict')))[:78]}"
            return VerificationResult(
                verified=is_theft,
                confidence=conf,
                reason=reason,
                backend=self.backend,
                est_input_tokens=in_tok,
                est_output_tokens=out_tok,
                grid_image=grid,
            )

        parsed, in_tok, out_tok = self._call_remote(b64)
        self.total_calls += 1
        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok

        conf = float(parsed.get("c", parsed.get("conf", stage1_score)))
        if "shelf_reach" in parsed or "body_conceal" in parsed:
            is_theft = bool(parsed.get("shelf_reach", False)) and bool(parsed.get("body_conceal", False)) and conf >= 0.50
        else:
            is_theft = bool(parsed.get("t", parsed.get("theft", False))) and conf >= self.confirm_threshold
        reason = str(parsed.get("r", parsed.get("reason", "vlm-verdict")))[:90]
        return VerificationResult(
            verified=is_theft,
            confidence=conf,
            reason=reason,
            backend=self.backend,
            est_input_tokens=in_tok,
            est_output_tokens=out_tok,
            grid_image=grid,
        )

    def _call_remote(self, img_b64: str, media_resolution: str = "MEDIA_RESOLUTION_MEDIUM") -> Tuple[dict, int, int]:
        try:
            if self.backend == "gemini":
                api_key = os.getenv("GEMINI_API_KEY", "").strip()
                if not api_key:
                    return {"t": False, "c": 0.0, "r": "missing-GEMINI_API_KEY"}, 0, 0
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={api_key}"
                payload = {
                    "contents": [
                        {
                            "parts": [
                                {"text": COMPACT_PROMPT},
                                {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                            ]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.0,
                        "maxOutputTokens": self.max_output_tokens,
                        "responseMimeType": "application/json",
                        "mediaResolution": media_resolution,
                    },
                }
                resp = None
                for attempt in range(3):
                    resp = requests.post(url, json=payload, timeout=30)
                    if resp.status_code == 429 and attempt < 2:
                        time.sleep(3.0 * (attempt + 1))
                        continue
                    break
                assert resp is not None
                resp.raise_for_status()
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                usage = data.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount", EST_VISION_TOKENS_512 + EST_PROMPT_TOKENS))
                out_tok = int(usage.get("candidatesTokenCount", 20))
                return _parse_json_safe(text), in_tok, out_tok

            if self.backend == "ollama":
                payload = {
                    "model": self.model,
                    "stream": False,
                    "format": "json",
                    "options": {"num_predict": self.max_output_tokens, "temperature": 0.0},
                    "messages": [{"role": "user", "content": COMPACT_PROMPT, "images": [img_b64]}],
                }
                resp = requests.post(self.endpoint, json=payload, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                text = data.get("message", {}).get("content", "{}")
                in_tok = int(data.get("prompt_eval_count", EST_VISION_TOKENS_512 + EST_PROMPT_TOKENS))
                out_tok = int(data.get("eval_count", 20))
                return _parse_json_safe(text), in_tok, out_tok

            if self.backend == "openai_compat":
                api_key = os.getenv("VLM_API_KEY", "")
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {
                    "model": self.model,
                    "max_tokens": self.max_output_tokens,
                    "temperature": 0.0,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": COMPACT_PROMPT},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}", "detail": "low"},
                                },
                            ],
                        }
                    ],
                }
                resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                in_tok = int(usage.get("prompt_tokens", EST_VISION_TOKENS_512 + EST_PROMPT_TOKENS))
                out_tok = int(usage.get("completion_tokens", 20))
                return _parse_json_safe(text), in_tok, out_tok
        except Exception as exc:
            return {"t": False, "c": 0.0, "r": f"vlm-error:{type(exc).__name__}"}, 0, 0

        return {"t": False, "c": 0.0, "r": "unknown-backend"}, 0, 0
