"""Strict COCO ordering; confidence is never annotation visibility."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from backend.config import SETTINGS

COCO_KEYPOINTS = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
                  'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                  'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
                  'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
SKELETON = [(15,13),(13,11),(16,14),(14,12),(11,12),(5,11),(6,12),
            (5,6),(5,7),(6,8),(7,9),(8,10),(1,2),(0,1),(0,2),(1,3),(2,4),(3,5),(4,6)]
PoseName = Literal['vitpose_h', 'hrnet_w48']

class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

class Options(StrictModel):
    mode: Literal['standard', 'high_quality', 'maximum_quality'] = 'maximum_quality'
    detector_model: Literal['yolov8x'] = 'yolov8x'
    pose_model: PoseName | None = None
    detection_confidence: float = Field(SETTINGS['detection_confidence'], ge=0, le=1)
    nms_threshold: float = Field(SETTINGS['nms_threshold'], gt=0, le=1)
    detector_resolution: int = Field(SETTINGS['detector_resolution'], ge=320, le=4096, multiple_of=32)
    keypoint_confidence: float = Field(SETTINGS['keypoint_confidence'], ge=0, le=1)
    bbox_padding: float = Field(SETTINGS['bbox_padding'], ge=0, le=1)
    tta: bool | None = None
    fusion: bool | None = None
    fusion_threshold: float = Field(SETTINGS['fusion_threshold'], ge=0, le=1)
    fusion_strategy: Literal['primary', 'mean_on_agreement'] = 'primary'

    def resolved(self):
        primary = self.pose_model or ('hrnet_w48' if self.mode == 'standard' else 'vitpose_h')
        return primary, self.tta if self.tta is not None else self.mode != 'standard', self.fusion if self.fusion is not None else self.mode == 'maximum_quality'

class RawPoint(StrictModel):
    x: float | None
    y: float | None
    confidence: float | None

class Keypoint(RawPoint):
    name: str
    needs_review: bool = False
    disagreement: float | None = None
    reasons: list[str] = Field(default_factory=list)

class Person(StrictModel):
    bbox: tuple[float, float, float, float]
    detection_confidence: float = Field(ge=0, le=1)
    keypoints: list[Keypoint] = Field(min_length=17, max_length=17)
    raw_predictions: dict[str, list[RawPoint]]
    needs_review: bool
    @model_validator(mode='after')
    def check_order(self):
        if [p.name for p in self.keypoints] != COCO_KEYPOINTS:
            raise ValueError('Expected exact COCO 17 keypoint ordering')
        x1,y1,x2,y2 = self.bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError('Invalid xyxy bounding box')
        if any(len(points) != 17 for points in self.raw_predictions.values()):
            raise ValueError('Each raw prediction must contain 17 keypoints')
        return self

class Prediction(StrictModel):
    filename: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    mode: str
    model_information: dict
    persons: list[Person]
    number_of_persons: int
    inference_seconds: float
    warnings: list[str] = Field(default_factory=list)
    @model_validator(mode='after')
    def check_bounds(self):
        if self.number_of_persons != len(self.persons):
            raise ValueError('Person count mismatch')
        for person in self.persons:
            x1,y1,x2,y2 = person.bbox
            if not (0 <= x1 < x2 <= self.width and 0 <= y1 < y2 <= self.height):
                raise ValueError('Bounding box outside image')
        return self

class ExportRequest(StrictModel):
    predictions: list[Prediction] = Field(min_length=1, max_length=100)
    visibility_policy: Literal['unlabeled', 'provisional_visible', 'provisional_occluded'] = 'provisional_visible'

class BatchItem(StrictModel):
    filename: str
    source_index: int = 0
    member_index: int | None = None
    prediction: Prediction | None = None
    error: str | None = None

class BatchResponse(StrictModel):
    results: list[BatchItem]
