"""Functions used to post-process the raw output from the PointPillars model.

This module contains functions that decode the PointPillars predictions into bounding boxes and perform non-maximum
suppression (NMS).
"""

import torch

from model.iou import get_iou


def decode_predictions(device, predictions, anchors, thresholds, batch_size, n_classes):
    """Decode raw model predictions into scored bounding boxes

    The classification logits are converted to confidence scores using the sigmoid function and then filtered by class-
    specific positive thresholds. The regression deltas are converted to bounding boxes using a separate function,
    decode_bounding_boxes.

    Args:
        device: torch.device, the CPU or CUDA device used for computation.
        predictions: dictionary, the model predictions with keys "cls" and "reg"
            cls: torch.Tensor of shape (batch, n_anchors*n_classes, height, width). These are the classification logits.
            reg: torch.Tensor of shape (batch, n_anchors*6, height, width). These are the regression deltas consisting
                of normalized distance from the anchor's center about x and y, the log ratios of the box size about x
                and y, and the sin and cos of the change in heading.
        anchors: torch.Tensor of shape (n_anchors, 9). Each anchor is [x, y, size_x, size_y, heading, min_x, min_y,
            max_x,max_y] and min/max values define the axis aligned corners.
        thresholds: dictionary, the class-specific confidence thresholds for a positive detection. Each key is a
            class_id and the corresponding value is a float from 0.-1.0.
        batch_size: int, the number of samples in the batch.
        n_classes: int, number of classes.

    Returns:
        tuple: contains (batch_boxes, batch_scores, batch labels). Each item in the tuple is a list with len equal to
            the batch size.
            batch_boxes: list(torch.Tensor), the shape for each sample in the batch is (n_detections, 5). An
                individual box contains [x, y, size_x, size_y, heading].
            batch_scores: list(torch.Tensor), the shape is (n_detections) and each item is a confidence score.
            batch_labels: list(torch.Tensor), the shape is (n_detections) and each item is a class_id.
    """
    batch_boxes = []
    batch_scores = []
    batch_labels = []

    for b in range(batch_size):
        cls_predictions = predictions["cls"][b]
        reg_predictions = predictions["reg"][b]

        grid_height = cls_predictions.shape[1]
        grid_width = cls_predictions.shape[2]
        # The input shape contains n_anchors*n_classes, this basically unflattens to get n_anchors for each cell on the
        # grid.
        n_anchors_location = cls_predictions.shape[0] // n_classes

        cls_predictions = cls_predictions.view(n_anchors_location, n_classes, grid_height, grid_width).permute(2, 3, 0,
                                                                                                               1)
        reg_predictions = reg_predictions.view(n_anchors_location, 6, grid_height, grid_width).permute(2, 3, 0, 1)
        # The sigmoid functions maps the raw logits to 0-1.
        cls_scores = torch.sigmoid(cls_predictions)
        # This finds the highest scoring class for each location on the grid.
        max_scores, max_classes = cls_scores.max(dim=-1)
        # This build a grid for the thresholds for each class. It defaults to one and then reassigns
        # using entries found in the threshold dictionary. A mask is used to filter any scores less
        # the corresponding grid entry.
        threshold_grid = torch.full_like(max_scores, 1.)
        for cls, threshold in thresholds.items():
            threshold_grid[max_classes == cls] = threshold
        threshold_mask = max_scores >= threshold_grid
        if not threshold_mask.any():
            batch_boxes.append(torch.zeros((0, 5), device=device))
            batch_scores.append(torch.zeros(0, device=device))
            batch_labels.append(torch.zeros(0, device=device))
            continue
        valid_scores = max_scores[threshold_mask]
        valid_classes = max_classes[threshold_mask]

        # The grid coordinates and matching anchor for passing detections are flattened to pull the relevant
        # anchors needed to apply the regression deltas to the anchors and derive the bounding boxes.
        y_inds, x_inds, anchor_inds = torch.where(threshold_mask)
        anchors_inds_flattened = (y_inds * grid_width + x_inds) * n_anchors_location + anchor_inds
        valid_anchors = anchors[anchors_inds_flattened]
        valid_reg = reg_predictions[y_inds, x_inds, anchor_inds]

        decoded_boxes = decode_bounding_boxes(valid_anchors, valid_reg)

        batch_boxes.append(decoded_boxes)
        batch_scores.append(valid_scores)
        batch_labels.append(valid_classes)

    return batch_boxes, batch_scores, batch_labels


def decode_bounding_boxes(anchors, deltas):
    """ Decode anchor regression deltas to bounding boxes.

    The deltas for the bounding box center positions are normalized based on the anchor sizes about x and y. The
    bounding box center can then be found by multiplying the anchor size by the regression value and adding to the
    anchor center coordinate: x = anchor x coordinate + dx * anchor size x. The sizes about x and y use log ratio, so
    the bounding box length and width can be found using: size x = anchor size x * exp(dsize_x). Finally, the heading is
    described by the sin and cosine of the difference between anchor and box headings. The bounding box heading can be
    found in three steps 1) get the heading delta using: heading delta = atan2(sin(dheading),cos(dheading)) 2) update
    the heading with delta: heading = anchor heading + heading delta  3) normalize heading to -pi,pi: heading =
    atan2(sin(heading), cos(heading)).

    Args:
        anchors: torch.Tensor of shape (n_anchors, 9). Each anchor is [x, y, size_x, size_y, heading, min_x, min_y,
            max_x,max_y] and min/max values define the axis aligned corners. Note that these are only the anchors that
            correspond to the deltas for detected objects.
        deltas: torch.Tensor of shape (n, 6). Each item contains [dx, dy, dsize_x, dsize_y, sin(dheading),
                cos(dheading)].

    Returns:
        torch.Tensor: the bounding boxes of shape (n, 5) where each box is [x, y, size_x, size_y, heading].
    """
    anchor_center_x = anchors[:, 0]
    anchor_center_y = anchors[:, 1]
    anchor_size_x = anchors[:, 2]
    anchor_size_y = anchors[:, 3]
    anchor_heading = anchors[:, 4]

    # Calculate offset from anchor center. Regression delta is normalized by anchor_size.
    x = anchor_center_x + deltas[:, 0] * anchor_size_x
    y = anchor_center_y + deltas[:, 1] * anchor_size_y

    # Calculate the size. Regression delta in this case is from log ratio of anchor/ground truth sizes.
    size_x = anchor_size_x * torch.exp(deltas[:, 2])
    size_y = anchor_size_y * torch.exp(deltas[:, 3])

    # The heading delta is represented through sin and cosine of the heading delta between gt/anchors.
    heading_delta = torch.atan2(deltas[:, 4], deltas[:, 5])

    # Update the heading for bounding box and normalize to -pi,pi
    heading = anchor_heading + heading_delta
    heading = torch.atan2(torch.sin(heading), torch.cos(heading))

    return torch.stack([x, y, size_x, size_y, heading], dim=1)


def nms(device, batch_boxes, batch_scores, batch_labels, nms_dict):
    """Apply per class, non-maximum suppression to remove duplicate detections.

    NMS removes overlapping detections likely to be duplicates. This implementation allows per class thresholds to
    accommodate variation between classes. For example, pedestrian bounding boxes would be more expected to overlap and
    have softer boundaries than a vehicle. The boxes are sorted by confidence with the highest score being kept. Any
    other boxes of the same class with an IoU greater than the threshold are removed. This is repeated through the
    remaining boxes and the trimmed boxes are returned.

    Args:
        device: torch.device, the CPU or CUDA device used for computation.
        batch_boxes: list(torch.Tensor), the shape for each sample in the batch is (n_detections, 5). An
            individual box contains [x, y, size_x, size_y, heading].
        batch_scores: list(torch.Tensor), the shape is (n_detections) and each item is a confidence score.
        batch_labels: list(torch.Tensor), the shape is (n_detections) and each item is a class_id.
        nms_dict: dictionary of class-specific thresholds. Keys are the class ids and the values are the IoU thresholds
            over which the lower scoring match is pruned.

    Returns:
        tuple: (batch_boxes, batch_scores, batch_labels). This is the same type as the input, but with counts reduced by
            NMS filtering if applicable.
    """
    if len(batch_boxes) == 0:
        return batch_boxes, batch_scores, batch_labels
    batch_passed_boxes = []
    batch_passed_scores = []
    batch_passed_labels = []

    for b in range(len(batch_boxes)):
        boxes = batch_boxes[b]
        labels = batch_labels[b]
        scores = batch_scores[b]
        frame_boxes = []
        frame_scores = []
        frame_labels = []
        for key in nms_dict:
            # This mask filters by class id.
            mask = labels == key
            if mask.any():
                # The boxes and scores are filtered by class and then sorted by descending score.
                class_boxes = boxes[mask]
                class_scores = scores[mask]
                sorted_inds = torch.argsort(class_scores, descending=True)
                class_boxes = class_boxes[sorted_inds]
                class_scores = class_scores[sorted_inds]
                # valid_mask is used to track viable remaining boxes. If a box is found to have lower confidence
                # duplicates, the duplicates are set to False in the mask to avoid testing that box against others in
                # subsequent iterations.
                valid_mask = torch.ones(len(class_boxes), dtype=torch.bool, device=device)

                for i in range(len(class_boxes)):
                    if not valid_mask[i]:
                        continue
                    # This gets IoU for the highest scoring remaining box and all lower scoring boxes on the list.
                    ious = get_iou(class_boxes[i].unsqueeze(0), class_boxes[i + 1:])
                    # Switch all overlapping boxes that exceed the threshold to False.
                    valid_mask[i + 1:][ious[0] > nms_dict[key]] = False
                frame_boxes.append(class_boxes[valid_mask])
                frame_scores.append(class_scores[valid_mask])
                frame_labels.append(
                    torch.full((valid_mask.sum(),), key, dtype=torch.long, device=device))

        if len(frame_boxes) > 0:
            batch_passed_boxes.append(torch.cat(frame_boxes, dim=0))
            batch_passed_scores.append(torch.cat(frame_scores, dim=0))
            batch_passed_labels.append(torch.cat(frame_labels, dim=0))
        else:
            batch_passed_boxes.append(torch.zeros((0, 5), device=device))
            batch_passed_scores.append(torch.zeros(0, device=device))
            batch_passed_labels.append(torch.zeros(0, dtype=torch.long, device=device))

    return batch_passed_boxes, batch_passed_scores, batch_passed_labels
