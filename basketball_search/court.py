"""Regenerate a top-down court projection from a local broadcast file."""

import argparse
import os
from pathlib import Path

from .commentary import offset_seconds


def project_frame(video_path, offset, output_dir, api_key):
    import cv2
    import numpy as np
    from tqdm import tqdm

    import supervision as sv
    from inference import get_model
    from sports import (
        TeamClassifier,
        MeasurementUnit,
        ViewTransformer,
    )
    from sports.basketball import (
        CourtConfiguration,
        League,
        draw_court,
        draw_points_on_court,
    )


    TEAM_NAMES = {0: "Group 1", 1: "Group 2"}
    TEAM_COLORS = {"Group 1": "#1d428a", "Group 2": "#fdb927"}

    config = CourtConfiguration(
        league=League.NBA,
        measurement_unit=MeasurementUnit.FEET
    )

    PLAYER_DETECTION_MODEL_ID = "basketball-player-detection-3-ycjdo/4"
    PLAYER_DETECTION_MODEL_CONFIDENCE = 0.4
    PLAYER_DETECTION_MODEL_IOU_THRESHOLD = 0.9
    PLAYER_CLASS_IDS = [3, 4, 5, 6, 7]

    KEYPOINT_DETECTION_MODEL_ID = "basketball-court-detection-2/14"
    KEYPOINT_DETECTION_MODEL_CONFIDENCE = 0.2
    KEYPOINT_DETECTION_MODEL_ANCHOR_CONFIDENCE = 0.5
    PLAYER_DETECTION_MODEL = get_model(PLAYER_DETECTION_MODEL_ID, api_key=api_key)
    KEYPOINT_DETECTION_MODEL = get_model(KEYPOINT_DETECTION_MODEL_ID, api_key=api_key)

    def extract_frame(video_path, sec):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_idx = int(fps * sec)

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        ok, frame = cap.read()
        cap.release()

        if not ok:
            return None
        return frame

    def detect_players(frame):
        result = PLAYER_DETECTION_MODEL.infer(
            frame,
            confidence=PLAYER_DETECTION_MODEL_CONFIDENCE,
            iou_threshold=PLAYER_DETECTION_MODEL_IOU_THRESHOLD, class_agnostic_nms=False
        )[0]
        detections = sv.Detections.from_inference(result)
        return detections[np.isin(detections.class_id, PLAYER_CLASS_IDS)]

    def detect_court_keypoints(frame):
        result = KEYPOINT_DETECTION_MODEL.infer(
            frame,
            confidence=KEYPOINT_DETECTION_MODEL_CONFIDENCE
        )[0]
        return sv.KeyPoints.from_inference(result)

    def build_team_classifier(video_path, stride=30):
        print("Starting to build team classifier")

        frame_gen = sv.get_video_frames_generator(
            source_path=str(video_path),
            stride=stride
        )

        crops = []
        for frame in tqdm(frame_gen, desc="Sampling frames"):
            detections = detect_players(frame)
            if len(detections) == 0:
                continue

            boxes = sv.scale_boxes(detections.xyxy, factor=0.4)
            for box in boxes:
                crop = sv.crop_image(frame, box)
                crops.append(crop)

        if len(crops) == 0:
            raise RuntimeError("No player crops collected — cannot train TeamClassifier.")

        classifier = TeamClassifier(device="cuda")
        classifier.fit(crops)

        print("TeamClassifier trained")
        return classifier

    def process_frame(frame):
        detections = detect_players(frame)
        if len(detections) == 0:
            return frame, None

        boxes = sv.scale_boxes(detections.xyxy, factor=0.4)
        crops = [sv.crop_image(frame, box) for box in boxes]
        TEAMS = np.array(team_classifier.predict(crops))

        team_colors = sv.ColorPalette.from_hex([
            TEAM_COLORS[TEAM_NAMES[0]],
            TEAM_COLORS[TEAM_NAMES[1]]
        ])
        box_annotator = sv.BoxAnnotator(
            color=team_colors,
            thickness=2,
            color_lookup=sv.ColorLookup.INDEX
        )

        annotated = box_annotator.annotate(
            scene=frame.copy(),
            detections=detections,
            custom_color_lookup=TEAMS
        )

        keypoints = detect_court_keypoints(frame)
        mask = keypoints.confidence[0] > KEYPOINT_DETECTION_MODEL_ANCHOR_CONFIDENCE
        if np.count_nonzero(mask) < 4:
            return annotated, None

        frame_landmarks = keypoints[:, mask].xy[0]
        court_landmarks = np.array(config.vertices)[mask]

        vt = ViewTransformer(
            source=frame_landmarks,
            target=court_landmarks
        )

        bottom_centers = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)
        court_xy = vt.transform_points(bottom_centers)

        court_img = draw_court(config=config)
        court_img = draw_points_on_court(
            config=config,
            xy=court_xy[TEAMS == 0],
            fill_color=sv.Color.from_hex(TEAM_COLORS[TEAM_NAMES[0]]),
            court=court_img
        )
        court_img = draw_points_on_court(
            config=config,
            xy=court_xy[TEAMS == 1],
            fill_color=sv.Color.from_hex(TEAM_COLORS[TEAM_NAMES[1]]),
            court=court_img
        )

        return annotated, court_img

    frame = extract_frame(video_path, offset_seconds(offset))
    if frame is None:
        raise ValueError(f"Could not read frame at {offset} from {video_path}")
    team_classifier = build_team_classifier(video_path, stride=120)
    annotated, court = process_frame(frame)
    if court is None:
        raise ValueError("Not enough player detections or court landmarks to render this frame")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for label, image in (("frame", annotated), ("court", court)):
        output = output_dir / f"play_{offset.replace(':', '-')}_{label}.png"
        if not cv2.imwrite(str(output), image):
            raise OSError(f"Could not write {output}")
        paths.append(output)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Local copy of the broadcast")
    parser.add_argument("offset", help="Broadcast offset such as 03:30")
    parser.add_argument("--output-dir", type=Path, default=Path("play-analysis/regenerated"))
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video file not found: {args.video}")
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        parser.error("Set ROBOFLOW_API_KEY before regenerating a projection")
    for path in project_frame(args.video, args.offset, args.output_dir, api_key):
        print(path)


if __name__ == "__main__":
    main()
