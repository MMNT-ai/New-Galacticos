"""Modular Target Player Re-ID package."""

from .descriptors import (
    _grass_mask, _sample_torso_lab, _zone_hsv_hist,
    estimate_camera_shift_px, estimate_pitch_cmc, extract_reid_descriptor,
    merge_reid_ema, reid_similarity, warp_bytetrack_state,
)
from .jersey_ocr import JerseyNumberReader, JerseyOcrResult, parse_jersey_json
from .siglip import (
    DEFAULT_SIGLIP_AUDIT_INTERVAL_SEC, SIGLIP_MODEL_ID, SigLIPAnchorEmbedder,
    TargetAnchorGallery, _letterbox_crop_rgb, get_shared_siglip, seed_gallery_from_preview,
)
from .stitcher import (
    _audit_target_every_5s, _select_best_reid_candidate,
    _tracklet_summary, stitch_and_verify_chunk_tracks,
)

__all__ = ['DEFAULT_SIGLIP_AUDIT_INTERVAL_SEC', 'JerseyNumberReader', 'JerseyOcrResult', 'SIGLIP_MODEL_ID', 'SigLIPAnchorEmbedder', 'TargetAnchorGallery', '_audit_target_every_5s', '_grass_mask', '_letterbox_crop_rgb', '_sample_torso_lab', '_select_best_reid_candidate', '_tracklet_summary', '_zone_hsv_hist', 'estimate_camera_shift_px', 'estimate_pitch_cmc', 'extract_reid_descriptor', 'get_shared_siglip', 'merge_reid_ema', 'parse_jersey_json', 'reid_similarity', 'seed_gallery_from_preview', 'stitch_and_verify_chunk_tracks', 'warp_bytetrack_state']
