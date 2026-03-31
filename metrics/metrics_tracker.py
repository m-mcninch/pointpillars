"""Track performance for object detection and get evaluation metrics.

This module provides evaluation metrics for object detection. It is intended for PointPillars but would work on other
models with predictions in the BEV plane and accompanying ground truth. The metrics are per-class precision, recall, F1,
and AP for a range of thresholds. The tracker also computes mAP across classes.
"""
import json
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch

from model.iou import get_iou


class PillarMetricsTracker:
    """Tracks model results and calculate performance metrics.

    This class tracks predictions and ground truth results across the evaluation frames, then computes evaluation
    metrics (F1, precision, recall, AP, mAP). It also has methods to display the results and save them to JSON.

    Args:
        class_name: list(str), the class names being evaluated.
        iou_thresholds: list(float), the IoU thresholds used when calculating AP. This is the threshold for determining
            if a bounding box is a False or True Positive.
        output_path: str, the path for saving the results in JSON format.
        conf_thresholds: list(float), the confidence thresholds for a positive detection from the model. Each value in
            the array will be tested. Default is [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].

    Attributes:
        predictions: list(dict), this is the inference results with each list entry being a dictionary for one frame.
            The dictionary has the following keys:
            boxes: torch.Tensor, the shape e is (n_detections, 5). An individual box contains [center x, center y,
                size_x, size_y, heading].
            scores: torch.Tensor, the shape is (n_detections) and each item is a confidence score.
            labels: torch.Tensor, the shape is (n_detections) and each item is a class_id.
        ground_truth: list(dict): the ground truth data with each list entry being one frame. The ground truth has keys:
            boxes: torch.Tensor, the shape is (m, 5). Each box has properties [center x, center y, size x, size y,
                heading].
            labels: torch.Tensor, the shape is (m). Each item is a class_id.
    """
    def __init__(self, class_names, iou_thresholds, output_path, conf_thresholds=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]):
        self.class_names = class_names
        self.iou_thresholds = iou_thresholds
        self.predictions = []
        self.ground_truth = []
        self.output_path = output_path
        self.conf_thresholds = conf_thresholds

    def add_data(self, predicted_boxes, predicted_scores, predicted_labels, gt_boxes, gt_labels):
        self.predictions.append({
            "boxes": predicted_boxes[0].cpu(),
            "scores": predicted_scores[0].cpu(),
            "labels": predicted_labels[0].cpu()
        })
        self.ground_truth.append({
            "boxes": gt_boxes.cpu(),
            "labels": gt_labels.cpu()
        })

    def calculate_metrics(self):
        """Calculate metrics for all frames under evaluation.

        For every class and IoU threshold, the code determines average precision (AP) using 11-point interpolation,
        precision, recall, and F1 for each class. In addition, true positives, false positives, and false negatives are
        tallied. There is also per per-class mAP across IoU thresholds and overall mAP across classes for each
        threshold.

        Returns:
             dictionary: a nested dictionary. The data is structured as results[class_name][metric] with the value as
             int or float. Data inclusive of all classes has "all" for the class_name key.
        """
        results = {class_name: {} for class_name in self.class_names}
        for iou_threshold in self.iou_thresholds:
            prediction_data = {i: [] for i in range(len(self.class_names))}
            n_gt_dict = defaultdict(int)
            for prediction, gt in zip(self.predictions, self.ground_truth):
                matched_prediction_inds = self.match_predictions_gt(
                    prediction["boxes"],
                    prediction["labels"],
                    gt["boxes"],
                    gt["labels"],
                    iou_threshold)
                for class_idx in range(len(self.class_names)):
                    class_mask = prediction["labels"] == class_idx
                    if not class_mask.any():
                        continue
                    class_scores = prediction["scores"][class_mask]
                    class_prediction_inds = torch.where(class_mask)[0]
                    matched_class_inds = [idx.item() in matched_prediction_inds for idx in class_prediction_inds]
                    prediction_data[class_idx].append((class_scores, matched_class_inds))

                for label in gt["labels"]:
                    n_gt_dict[self.class_names[label.item()]] += 1

            for class_idx, class_name in enumerate(self.class_names):
                class_metrics = self.calculate_class_metrics(class_idx, prediction_data[class_idx], n_gt_dict,
                                                             self.conf_thresholds)
                for key, metric in class_metrics.items():
                    if key == "AP":
                        results[class_name][f"AP@{iou_threshold:.2f}"] = metric
                    else:
                        results[class_name][f"{key}@iou{iou_threshold:.2f}"] = metric
        for class_name in self.class_names:
            aps = [val for key, val in results[class_name].items() if key.startswith("AP")]
            results[class_name]["mAP"] = np.mean(aps)
        all_map = np.mean([results[class_name]["mAP"] for class_name in self.class_names])
        results["all"] = {"mAP": all_map}
        for threshold in self.iou_thresholds:
            aps = []
            for class_name in self.class_names:
                key = f"AP@{threshold:.2f}"
                if key in results[class_name]:
                    aps.append(results[class_name][key])
            if aps:
                results["all"][f"mAP@{threshold:.2f}"] = np.mean(aps)
        return results

    def save_results(self, results):
        current_time = datetime.now()
        with open(self.output_path, "w") as f:
            json.dump(results, f, indent=2)

    def print_results(self, results):
        print("RESULTS")
        for class_name in self.class_names:
            print(f"{class_name}:")
            for key, val in results[class_name].items():
                print(f"{key}:{val}")
        print("Overall:")
        for key, val in results["all"].items():
            print(f"{key}:{val}")

    def calculate_class_metrics(self, class_idx, class_prediction_data, n_gt_dict,
                                thresholds=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]):
        class_name = self.class_names[class_idx]
        prediction_scores = []
        matched_predictions = []
        for scores, matches in class_prediction_data:
            for i in range(len(scores)):
                prediction_scores.append(scores[i].item())
                matched_predictions.append(matches[i])
        if len(prediction_scores) == 0:
            return {}
        metrics = {}
        sorted_inds = np.argsort(prediction_scores)[::-1]
        matched_predictions = np.array(matched_predictions)[sorted_inds]
        sorted_scores = np.array(prediction_scores)[sorted_inds]
        n_gt = n_gt_dict.get(class_name, 0)
        if n_gt == 0:
            return {}

        true_positive = np.cumsum(matched_predictions)
        false_positive = np.cumsum(~matched_predictions)

        for threshold in thresholds:
            valid_predictions = sorted_scores >= threshold
            if not valid_predictions.any():
                metrics[f"conf_{threshold:.2f}"] = {
                    "TP": 0,
                    "FP": 0,
                    "FN": int(n_gt),
                    "precision": 0,
                    "recall": 0,
                    "F1": 0
                }
                continue

            # Index of last confidence score that meets the threshold
            threshold_ind = np.where(valid_predictions)[0][-1]

            tp = int(true_positive[threshold_ind])
            fp = int(false_positive[threshold_ind])
            fn = int(n_gt - tp)
            if tp + fp > 0:
                precision = tp / (tp + fp)
            else:
                precision = 0.
            if n_gt > 0:
                recall = tp / n_gt
            else:
                recall = 0.
            if precision + recall > 0:
                f1 = (2 * precision * recall) / (precision + recall)
            else:
                f1 = 0.

            metrics[f"conf_{threshold:.2f}"] = {
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": precision,
                "recall": recall,
                "F1": f1
            }
        # AP calculation
        recall = true_positive / n_gt
        precision = true_positive / (true_positive + false_positive)
        ap = 0.0
        # 11 point interpolation
        for t in np.linspace(0, 1, 11):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap += p / 11.0
        metrics["AP"] = ap
        return metrics

    def match_predictions_gt(self, prediction_boxes, prediction_labels, gt_boxes, gt_labels, iou_threshold):
        """Match model predictions to ground truth boxes.

        This is a simple method that uses greedy matching. At each iteration the code takes the highest scoring
        prediction, pairs with gt, and removes them from subsequent iterations. This is repeated for either the length
        of predictions or gt, whichever is the lesser.

        Args:
            prediction_boxes: torch.Tensor, the predicted bounding boxes of shape (n, 5). Each box has properties
                [center x, center y, size x, size y, heading].
            prediction_labels: torch.Tensor the predicted labels of shape (n).
            gt_boxes: torch.Tensor of shape (m, 5). Each box has properties [center x, center y, size x, size y,
                heading].
            gt_labels: torch.Tensor of shape (m). Each entry is a ground truth label.
            iou_threshold: float, minimum IoU to qualify as a match between prediction and gt.

        Returns:
             set(int): all prediction indices successfully matched to ground truth.
        """
        if len(prediction_boxes) == 0 or len(gt_boxes) == 0:
            return set()
        ious = get_iou(prediction_boxes, gt_boxes)
        # The iou function returns a grid for each pairing between gt and prediction. This zeros
        # values in which the classes aren't matched.
        class_mask = prediction_labels.unsqueeze(1) == gt_labels.unsqueeze(0)
        ious = ious * class_mask.float()

        matched_predictions = set()

        # The gt-prediction pairing is capped at the maximum possible number of possible matches.
        # The loop find the highest scoring pair, adds it as
        for _ in range(min(len(prediction_boxes), len(gt_boxes))):
            max_iou = ious.max()
            if max_iou < iou_threshold:
                break
            pred_idx, gt_idx = torch.where(ious == max_iou)
            pred_idx = pred_idx[0].item()
            gt_idx = gt_idx[0].item()
            matched_predictions.add(pred_idx)

            # The remaining iou scores for the matched gt and prediction are removed from consideration
            # for subsequent pairs.
            ious[pred_idx, :] = 0
            ious[:, gt_idx] = 0

        return matched_predictions
