"""Evaluate PointPillars performance on Waymo Open Dataset v2.

This code was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for
Non-Commercial Use, available at waymo.com/open/terms, and your access and use of such work are governed by the terms
and conditions therein.

This module loads a PointPillars checkpoint and the Waymo dataset (after conversion), then uses the
PillarMetricsTracker class to evaluate the model performance. It can run across ranges of IoU and confidence thresholds
and produce per-class Average Precision, precision, and recall scores, as well mAP for the model. The results are saved
to JSON and printed to console.

Args:
    checkpoint: str, path to the model checkpoint. Defaults to "checkpoints/wpoch_100.pth".
    split: str, the dataset split being evaluated. Defaults to "validation".
    config: path to the model configuration file. Defaults to "config/pillars.yaml".
    n_frames: the number of frame used for evaluation. If set to None all frames are used. Defaults to None.
    output_path: the path to save the results in JSON format. Defaults to "metrics/epoch_100_40x30.json
"""

import argparse
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

from datasets.waymo_v2_dataset import WaymoDataset
from metrics.metrics_tracker import PillarMetricsTracker
from model.anchors import create_axis_aligned_anchors
from model.pointpillars import PointPillars
from model.prediction import decode_predictions, nms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/epoch_100.pth")
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--config", type=str, default="config/pillars.yaml")
    parser.add_argument("--n_frames", type=int, default=None)
    parser.add_argument("--output_path", type=str, default="metrics/epoch_100_40x30.json")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running inference test on device: {device}")

    dataset_dir = Path(config["paths"]["dataset_dir"])
    split = args.split
    classes = config["model"]["detection"]["classes"]

    roi = {
        "x_min": config["model"]["grid"]["x_min"],
        "x_max": config["model"]["grid"]["x_max"],
        "y_min": config["model"]["grid"]["y_min"],
        "y_max": config["model"]["grid"]["y_max"],
        "z_min": config["model"]["grid"]["z_min"],
        "z_max": config["model"]["grid"]["z_max"]
    }

    wds = WaymoDataset(
        dataset_dir=dataset_dir,
        split=split,
        datatypes=["lidar", "lidar_box"],
        training=False,
        lidar_augmentation_dict=None,
        samples_per_epoch=args.n_frames,
        laser_ids=config["dataset"]["laser_ids"],
        camera_ids=config["dataset"]["camera_ids"],
        include_lidar_second_return=config["dataset"]["include_lidar_second_return"],
        roi=roi)
    if args.n_frames is not None:
        n_frames = min(args.n_frames, len(wds))
    else:
        n_frames = len(wds)
    print(f"Dataset ({split}) loaded.")
    print(f"Evaluation will run on {n_frames} frames.")
    iou_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    conf_thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    metrics_tracker = PillarMetricsTracker(classes, iou_thresholds, args.output_path, conf_thresholds)
    anchor_configs = config["anchors"]
    anchor_thresholds = config["anchor_thresholds"]
    x_min = config["model"]["grid"]["x_min"]
    x_max = config["model"]["grid"]["x_max"]
    y_min = config["model"]["grid"]["y_min"]
    y_max = config["model"]["grid"]["y_max"]
    pillar_size = config["model"]["grid"]["pillar_size"]
    stride = config["model"]["strides"][0]
    grid_dim = [int((y_max - y_min) / (pillar_size * stride)), int((x_max - x_min) / (pillar_size * stride))]
    # Ensure rotations are tensors
    for anchor_config in anchor_configs:
        if not isinstance(anchor_config["rotation"], torch.Tensor):
            anchor_config["rotation"] = torch.tensor(anchor_config["rotation"], dtype=torch.float32, device=device)
    anchors, anchor_class_ids, anchor_positive_thresholds, anchor_negative_thresholds = create_axis_aligned_anchors(
        pillar_size=pillar_size * stride,
        x_min=x_min,
        y_min=y_min,
        grid_dim=grid_dim,
        anchor_configs=anchor_configs,
        anchor_thresholds=anchor_thresholds,
        device=device
    )

    print(f"Completed {len(anchors)} anchors for {grid_dim[0]}X{grid_dim[1]} grid.")

    model = PointPillars(
        n_input_features=config["model"]["features"]["n_input_features"],
        n_classes=len(classes),
        n_anchors=len(anchor_class_ids),
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        pillar_size=pillar_size,
        max_points_pillar=config["model"]["points"]["max_points_pillar"],
        max_pillars=config["model"]["points"]["max_pillars"],
        strides=config["model"]["strides"],
        pillar_subsample_block_size=config["model"]["points"]["subsample_block_size"],
        include_intensity=config["model"]["features"]["intensity"],
        include_elongation=config["model"]["features"]["elongation"],
        intensity_norm=config["model"]["normalization"]["intensity"],
        elongation_norm=config["model"]["normalization"]["elongation"],
        device=device
    )
    # The confidence score necessary for a positive match, as well as the NMS value over which overlapping detections
    # dropped, are class-specific parameters in the model's yaml config.
    conf_thresholds = config["inference"]["conf"]
    nms_thresholds = config["inference"]["nms"]
    conf_dict = {}
    nms_dict = {}
    for i in range(len(classes)):
        conf_dict[i] = conf_thresholds[i]
        nms_dict[i] = nms_thresholds[i]

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded PointPillars model from checkpoint {args.checkpoint}")
    model.to(device)
    model.eval()

    with torch.no_grad():
        for idx in tqdm(range(n_frames)):
            frame = wds[idx]
            points = frame["points"].unsqueeze(0).to(device)
            bboxes_3d = frame["bboxes_3d"]
            labels_3d=frame["labels_3d"]
            if len(bboxes_3d) > 0:
                gt_boxes = bboxes_3d[:, [0, 1, 3, 4, 6]]
                gt_labels = labels_3d
            else:
                gt_boxes = torch.zeros((0, 5), device=device)
                gt_labels = torch.zeros(0, dtype=torch.long)
            batch_inds = torch.zeros((len(frame["points"]), 1), device=device)
            points = torch.cat([batch_inds, points[0]], dim=1)

            # Run inference on single frame
            predictions = model(points, 1)

            # Decode predictions, this returns the first pass predicted boxes and class ids and scores
            prediction_boxes, prediction_scores, prediction_labels = decode_predictions(device, predictions, anchors,
                                                                                        conf_dict, 1, len(classes))
            # This runs NMS to remove duplicate detections
            prediction_boxes, prediction_scores, prediction_labels = nms(device, prediction_boxes, prediction_scores,
                                                                         prediction_labels, nms_dict)
            # The ground truth and predictions are sent to the metrics tracker for evaluation after completing pass
            # through the data.
            metrics_tracker.add_data(prediction_boxes, prediction_scores, prediction_labels, gt_boxes, gt_labels)

    #  This step runs the actual evaluation of the model's performance and requests the output. This step needs better user feedback.
    results = metrics_tracker.calculate_metrics()
    metrics_tracker.save_results(results)
    metrics_tracker.print_results(results)


if __name__ == "__main__":
    main()
