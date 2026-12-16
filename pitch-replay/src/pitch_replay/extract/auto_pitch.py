"""Deliberately opt-in user-supplied keypoint model. No weights bundled."""

from pathlib import Path
import numpy as np
from . import import_ultralytics
from .calibration import FrameMapping, pitch_grid
from .homography import CalibrationError, fit_homography, unproject
from .pitch_model import LANDMARKS

# Ordered by columns from left goal line to right goal line; top/far is -y.
DEFAULT_KEYPOINT_NAMES = [
    "left_corner_far",
    "left_penalty_area_top_left",
    "left_goal_area_top_left",
    "left_goal_area_bottom_left",
    "left_penalty_area_bottom_left",
    "left_corner_near",
    "left_goal_area_top_right",
    "left_goal_area_bottom_right",
    "left_penalty_spot",
    "left_penalty_area_top_right",
    "left_penalty_area_bottom_right",
    "halfway_far",
    "centre_circle_top",
    "centre_circle_bottom",
    "halfway_near",
    "right_penalty_area_top_left",
    "right_penalty_area_bottom_left",
    "right_penalty_spot",
    "right_goal_area_top_left",
    "right_goal_area_bottom_left",
    "right_corner_far",
    "right_penalty_area_top_right",
    "right_goal_area_top_right",
    "right_goal_area_bottom_right",
    "right_penalty_area_bottom_right",
    "right_corner_near",
    "centre_circle_left",
    "centre_circle_right",
    "left_penalty_arc_far",
    "left_penalty_arc_near",
    "right_penalty_arc_far",
    "right_penalty_arc_near",
]


def roboflow_pitch_coords_32(length: float = 105.0, width: float = 68.0) -> np.ndarray:
    """Roboflow SoccerPitchConfiguration 32 landmarks centered at (0, 0), y=-W/2 far, y=+W/2 near."""
    hl, hw = length / 2.0, width / 2.0
    pb_l, pb_hw = 16.5, 20.16
    gb_l, gb_hw = 5.5, 9.16
    pen_d, cc_r = 11.0, 9.15
    return np.array(
        [
            (-hl, -hw), (-hl, -pb_hw), (-hl, -gb_hw), (-hl, gb_hw), (-hl, pb_hw), (-hl, hw),  # 0..5
            (-hl + gb_l, -gb_hw), (-hl + gb_l, gb_hw), (-hl + pen_d, 0.0),  # 6..8
            (-hl + pb_l, -pb_hw), (-hl + pb_l, -gb_hw), (-hl + pb_l, gb_hw), (-hl + pb_l, pb_hw),  # 9..12
            (0.0, -hw), (0.0, -cc_r), (0.0, cc_r), (0.0, hw),  # 13..16
            (hl - pb_l, -pb_hw), (hl - pb_l, -gb_hw), (hl - pb_l, gb_hw), (hl - pb_l, pb_hw),  # 17..20
            (hl - pen_d, 0.0), (hl - gb_l, -gb_hw), (hl - gb_l, gb_hw),  # 21..23
            (hl, -hw), (hl, -pb_hw), (hl, -gb_hw), (hl, gb_hw), (hl, pb_hw), (hl, hw),  # 24..29
            (-cc_r, 0.0), (cc_r, 0.0),  # 30..31
        ],
        dtype=np.float64,
    )


def as_numpy(tensor):
    return tensor.cpu().numpy() if hasattr(tensor, "cpu") else np.asarray(tensor)


class KeypointModelMapper:
    def __init__(
        self,
        weights: Path,
        device: str = "auto",
        keypoint_names: list[str] | None = None,
        min_confidence: float = 0.5,
        smooth_s: float = 0.4,
        schema: str = "pitch_replay",
        pitch_length: float = 105.0,
        pitch_width: float = 68.0,
    ):
        self.model = import_ultralytics()(str(weights))
        self.weights, self.device = Path(weights), device
        self.schema = schema
        if schema == "roboflow_32":
            self._coords = roboflow_pitch_coords_32(pitch_length, pitch_width)
            self.keypoint_names = [f"rf_kpt_{i}" for i in range(32)]
        else:
            self.keypoint_names = keypoint_names or DEFAULT_KEYPOINT_NAMES
            if set(self.keypoint_names) - LANDMARKS.keys():
                raise CalibrationError("unknown model landmark names")
            self._coords = np.array([LANDMARKS[n] for n in self.keypoint_names], dtype=np.float64)
        self.min_confidence, self.smooth_s = min_confidence, smooth_s

    def map_frames(self, reader, segments):
        # Import here keeps optional model/device dependencies out of viewer imports.
        from .device import select_device

        result = [
            FrameMapping(None, float("inf"), False) for _ in range(reader.info.n_frames)
        ]
        grid = pitch_grid()
        for sid, s in enumerate(segments):
            if not s.usable:
                continue
            for f in range(s.start_frame, s.end_frame + 1):
                prediction = self.model.predict(
                    reader.read(f), device=select_device(self.device), verbose=False
                )[0]
                kp = prediction.keypoints
                if kp is None or len(as_numpy(kp.xy)) == 0:
                    continue
                xy, conf = as_numpy(kp.xy)[0], as_numpy(kp.conf)[0]
                if len(xy) != len(self.keypoint_names):
                    raise CalibrationError(
                        "model keypoint count differs from keypoint_names"
                    )
                good = conf >= self.min_confidence
                try:
                    fit = fit_homography(
                        xy[good],
                        self._coords[good],
                    )
                    result[f] = FrameMapping(fit.H, fit.residual_m, True, sid)
                except CalibrationError:
                    pass
            half = round(self.smooth_s * reader.info.fps / 2)
            original = [
                FrameMapping(
                    m.H.copy() if m.H is not None else None,
                    m.error_m,
                    m.usable,
                    m.segment_id,
                )
                for m in result
            ]
            for f in range(s.start_frame, s.end_frame + 1):
                if not original[f].usable:
                    continue
                lo, hi = f, f
                while lo > s.start_frame and f - lo < half and original[lo - 1].usable:
                    lo -= 1
                while hi < s.end_frame and hi - f < half and original[hi + 1].usable:
                    hi += 1
                px = np.mean(
                    [unproject(original[k].H, grid) for k in range(lo, hi + 1)], axis=0
                )
                result[f].H = fit_homography(px, grid).H
        return result
