"""Loss functions for training PointPillars

This module computes loss for PointPillars object detection using Focal Loss for classification and smooth L1 for
bounding box regression. The implementation uses 2D anchor-based matching.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.iou import get_axis_aligned_iou


class FocalLoss(nn.Module):
    """Implementation of Focal Loss for classification

    Focal loss is an extension of cross-entropy loss used to account for class imbalance: the goal is to down-weight
    loss for easily classified samples and emphasize challenging samples. The equation from Lin et al:
        FL(p_t)=-alpha * (1-p_t)^gamma * log(p_t) where
            p_t: the probability for a class.
            gamma: a variable focusing parameter.
            alpha: a class-specific weighting factor.

    Args:
        alpha: list(int), per class alpha values with default [0.25, 0.25, 0.25].
        gamma: float, the focusing parameter with default 2.0.

    Returns:
        torch.Tensor: loss values for each anchor that are summed across classes. Shape is (n_anchors).

    References:
        Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In
        Proceedings of the IEEE international conference on computer vision (pp. 2980-2988).
    """

    def __init__(self, alpha=[0.25, 0.25, 0.25], gamma=2.0):
        super().__init__()
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32).unsqueeze(0))
        self.gamma = gamma

    def forward(self, predictions, target):
        p = torch.sigmoid(predictions)
        cross_entropy_loss = F.binary_cross_entropy_with_logits(predictions, target, reduction="none")
        p_t = target * p + (1 - target) * (1 - p)
        alpha_t = target * self.alpha + (1 - target) * (1 - self.alpha)
        focal_weight = (1 - p_t).pow(self.gamma)
        focal_loss = alpha_t * focal_weight * cross_entropy_loss
        return focal_loss.sum(dim=1)


class PointPillarsLoss(nn.Module):
    """Loss function for training PointPillars that combines regression and focal losses.

    This class calculates regression, classification, and total loss. The first step is to assign ground truth to
    anchors using Intersection over Union (IoU). An IoU value greater than the positive value is considered a match,
    while an IoU below the negative threshold is background. Values between the two are considered ambiguous and ignored
    for loss calculations. There is a second pass to allow any unmatched ground truth to pass through as positive
    provided any anchor has an IoU>0. The next step is to calculate FocalLoss for each anchor. Then, regression loss is
    found for each positive using smooth L1 for position and size and MSE for the heaading. Regression and
    classification losses are normalized by the total number of positive anchors, and finally the total loss is the sum
    of both.

    Args:
        anchors: torch.Tensor, pre-computed anchors of shape (n_anchors,9). Each anchor consists of [x, y, size_x,
            size_y, heading, min_x, min_y, max_x, max_y]
        anchor_class_ids: torch.Tensor, the class id for each anchor
        anchor_positive_thresholds: torch.Tensor, the positive IoU threshold for each anchor
        anchor_negative_thresholds: torch.Tensor, the negative IoU threshold for each anchor
        classes: list(str), name of each class
        device: torch.device, the CPU or CUDA device used for computation
        cls_loss_weight: float, weight for classification loss. The default value is 1.0.
        reg_loss_weight: float, weight for regression loss. The default value is 2.0.
        reg_component_weights: torch.Tensor, weights applied to individual regression components. The components are
            [x,y,size_x,size_y, sin(heading), cos(heading)] and the loss  per component is scaled by the
            respective value in this tensor.
        focal_alpha: list(float), the per-class alpha values used in Focal Loss. The default is [0.25,0.25,0.25].
        focal_gamma: float, the gamma value used in Focal Loss. The default is 2.0.
        l_one_beta: float, the beta parameter for smooth L1 loss. This is the transition point between absolute and
            quadratic loss.
        feature_space: tuple(int), the spatial dimensions of the featuret, height and width

    Returns:
        dictionary: the loss dict returned by the forward method has keys cls_loss, reg_loss, and total_loss.
            cls_loss: torch.Tensor, a scalar tensor of type torch.float32. This is the classification Focal Loss.
            reg_loss: torch.Tensor, a scalar tensor of type torch.float32. This is the regression loss.
            total_loss: torch.Tensor, a scalar tensor of type torch.float32. This is the sum of classification and
                regression losses.
    """

    def __init__(
            self,
            anchors,
            anchor_class_ids,
            anchor_positive_thresholds,
            anchor_negative_thresholds,
            classes,
            device,
            cls_loss_weight=1.0,
            reg_loss_weight=2.0,
            reg_component_weights=torch.tensor([1., 1., 1., 1., 0.2, 0.2], dtype=torch.float32),
            focal_alpha=[0.25, 0.25, 0.25],
            focal_gamma=2.0,
            l_one_beta=0.1,
            feature_space=(192, 192),

    ):
        super().__init__()
        self.device = device
        self.anchors = anchors
        self.n_anchors_location = len(anchor_class_ids)
        self.anchor_class_ids = anchor_class_ids
        self.register_buffer("anchor_class_ids_grid",
                             self.anchor_class_ids.view(1, 1, self.n_anchors_location).expand(feature_space[0],
                                                                                              feature_space[1],
                                                                                              -1).contiguous())
        # Positive and negative thresholds are assigned for anchors. An IoU value greater than the positive threshold
        # indicates a match with ground truth. An IoU below the negative thresholds means no ground truth object
        # is located at the anchor. Any values between the two are considered ambiguous and ignored.
        self.anchor_positive_thresholds = anchor_positive_thresholds
        self.register_buffer("anchor_positive_thresholds_grid", self.anchor_positive_thresholds.view(1, 1,
                                                                                                     self.n_anchors_location).expand(
            feature_space[0], feature_space[1], -1).contiguous())
        self.anchor_negative_thresholds = anchor_negative_thresholds
        self.register_buffer("anchor_negative_thresholds_grid", self.anchor_negative_thresholds.view(1, 1,
                                                                                                     self.n_anchors_location).expand(
            feature_space[0], feature_space[1], -1).contiguous())
        self.classes = classes
        self.n_classes = len(classes)
        self.cls_loss_weight = cls_loss_weight
        self.reg_loss_weight = reg_loss_weight
        self.register_buffer("reg_component_weights", torch.tensor(reg_component_weights,
                                                                   dtype=torch.float32))  # weights for [x_c,y_c,size_x,size_y,heading]
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.l_one_beta = l_one_beta
        self.n_anchors = len(anchor_class_ids)
        self.feature_space = feature_space
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.reg_pos_loss = nn.SmoothL1Loss(reduction="none", beta=l_one_beta)
        self.reg_ang_loss = nn.MSELoss(reduction="none")

    def assign_targets(self, batch_size, gt_boxes,gt_labels):
        """This method assigns the ground truth bounding boxes to anchors.

        The ground truth bounding boxes are matched to anchors using IoU. Anchor over a class-specific positive
        threshold are labeled positive, while those under the negative threshold are background. Results between the
        thresholds are ambiguous and skipped when calculating loss. For positive anchors, the regression targets are
        normalized deltas that describe the translation and rotation between the anchor and ground truth.

        Args:
            batch_size: int, number of samples in the batch
            gt: torch.Tensor, the ground truth bounding boxes of shape (n_boxes, 9). Each box contains [batch_idx, x, y,
                z, size_x, size_y, size_z, heading, class_id].

        Returns:
            dict: the return dictionary has keys "cls_targets", "reg_targets", "positive_mask", and "negative_mask".
                cls_targets: torch.Tensor, the shape is (batch, grid height, grid width, n_anchors, n_classes). Each
                    anchor has one-hot encoding for the class target.
                reg_targets: torch.Tensor, the shape is (batch, grid height, grid width, n_anchors, 6). These are the
                    regression delta targets with each containing the normalized difference between the x and y center
                    coordinates, the log ratios of the size of the box about x and y, and the sin and cos values of the
                    change in heading.
                positive_mask: torch.Tensor, the shape is (batch, grid height, grid width, n_anchors). This is a boolean
                    mask for any anchors with positive matches to ground truth.
                negative_mask: torch.Tensor, the shape is (batch, grid height, grid width, n_anchors). This is a boolean
                    mask for any anchors considered background, or below the negative threshold.
        """
        cls_targets = torch.zeros(batch_size, self.feature_space[0], self.feature_space[1],
                                  self.n_anchors, self.n_classes, device=self.device)
        reg_targets = torch.zeros(batch_size, self.feature_space[0], self.feature_space[1],
                                  self.n_anchors, 6, device=self.device)
        positive_mask = torch.zeros(batch_size, self.feature_space[0], self.feature_space[1],
                                    self.n_anchors, dtype=torch.bool, device=self.device)
        negative_mask = torch.zeros(batch_size, self.feature_space[0], self.feature_space[1],
                                    self.n_anchors, dtype=torch.bool, device=self.device)

        for b in range(batch_size):
            batch_mask = (gt_boxes[:, 0] == b)
            if not batch_mask.any():
                negative_mask[b] = True
                continue
            # This line removes the batch index
            batch_gt = gt_boxes[batch_mask, 1:]
            # The format for lidar_box is [x,y,z,size_x,size_y,size_z,heading, class_id]. The 0 index in batch_gt is the batch index.
            batch_gt_2d = batch_gt[:, [0, 1, 3, 4, 6]]
            gt_classes = gt_labels[batch_mask]
            ious = get_axis_aligned_iou(self.anchors, batch_gt_2d, self.device)

            class_iou_mask = (self.anchor_class_ids_grid.view(-1).unsqueeze(1) == gt_classes.unsqueeze(0))
            ious[~class_iou_mask] = -1
            # Return highest iou score for each anchor
            max_ious_anchor, max_gt_anchor = ious.max(dim=1)
            max_ious_grid = max_ious_anchor.view(self.feature_space[0], self.feature_space[1], self.n_anchors_location)
            max_gt_grid = max_gt_anchor.view(self.feature_space[0], self.feature_space[1], self.n_anchors_location)
            positive_mask[b] = max_ious_grid >= self.anchor_positive_thresholds_grid
            negative_mask[b] = max_ious_grid < self.anchor_negative_thresholds_grid

            # This allows gt boxes with no match over threshold to pass an anchor to the positive mask
            # provided an iou value is >0.
            for gt_ind in range(len(batch_gt_2d)):
                gt_class = gt_classes[gt_ind]
                max_anchor_ind = ious[:, gt_ind].argmax()
                max_iou = ious[max_anchor_ind, gt_ind]
                if max_iou > 0:
                    # get anchor grid coordinates from flat index
                    anchor_y = max_anchor_ind // (self.feature_space[1] * self.n_anchors_location)
                    anchor_x = (max_anchor_ind % (
                            self.feature_space[1] * self.n_anchors_location)) // self.n_anchors_location
                    anchor_type = max_anchor_ind % self.n_anchors_location
                    # Check that class matches
                    if self.anchor_class_ids_grid[anchor_y, anchor_x, anchor_type] == gt_class:
                        positive_mask[b, anchor_y, anchor_x, anchor_type] = True
                        negative_mask[b, anchor_y, anchor_x, anchor_type] = False

            if positive_mask[b].any():
                positive_y, positive_x, positive_type = torch.where(positive_mask[b])
                positive_gt_inds = max_gt_grid[positive_y, positive_x, positive_type]
                positive_classes = gt_classes[positive_gt_inds]
                cls_targets[b, positive_y, positive_x, positive_type, positive_classes] = 1.0
                anchor_inds = (positive_y * self.feature_space[
                    1] + positive_x) * self.n_anchors_location + positive_type
                positive_anchors = self.anchors[anchor_inds]
                positive_gt = batch_gt_2d[positive_gt_inds]
                reg_targets_batch = torch.zeros((len(positive_anchors), 6), device=self.device,
                                                dtype=self.anchors.dtype)
                # The normalized difference between the centers of the anchors and gt bounding boxes.
                reg_targets_batch[:, 0] = (positive_gt[:, 0] - positive_anchors[:, 0]) / (positive_anchors[:, 2] + 1e-8)
                reg_targets_batch[:, 1] = (positive_gt[:, 1] - positive_anchors[:, 1]) / (positive_anchors[:, 3] + 1e-8)
                # This is regression for the length and width of the bounding boxes. Log ratio is used for
                # scale invariance.
                reg_targets_batch[:, 2] = torch.log(
                    torch.clamp(positive_gt[:, 2] / (positive_anchors[:, 2] + 1e-8), min=1e-6))
                reg_targets_batch[:, 3] = torch.log(
                    torch.clamp(positive_gt[:, 3] / (positive_anchors[:, 3] + 1e-8), min=1e-6))
                # This takes sin and cos of the heading difference to account for 180 degree problem,
                # instead of using (0,1) direction encoding like the original paper.
                heading_delta = positive_gt[:, 4] - positive_anchors[:, 4]
                reg_targets_batch[:, 4] = torch.sin(heading_delta)
                reg_targets_batch[:, 5] = torch.cos(heading_delta)
                reg_targets[b, positive_y, positive_x, positive_type] = reg_targets_batch
        return {
            "cls_targets": cls_targets,
            "reg_targets": reg_targets,
            "positive_mask": positive_mask,
            "negative_mask": negative_mask
        }

    def forward(self, predictions, gt_boxes,gt_labels):
        assert (predictions["cls"].shape[2], predictions["cls"].shape[3]) == self.feature_space
        batch_size = predictions["cls"].shape[0]
        cls_predictions = predictions["cls"].view(batch_size, self.n_anchors, self.n_classes, self.feature_space[0],
                                                  self.feature_space[1]).permute(0, 3, 4, 1, 2).contiguous().view(-1,
                                                                                                                  self.n_classes)
        reg_predictions = predictions["reg"].view(batch_size, self.n_anchors, 6, self.feature_space[0],
                                                  self.feature_space[1]).permute(0, 3, 4, 1, 2).contiguous()
        targets_dict = self.assign_targets(batch_size, gt_boxes,gt_labels)
        cls_targets = targets_dict["cls_targets"].view(-1, self.n_classes)
        positive_mask = targets_dict["positive_mask"].view(-1)
        negative_mask = targets_dict["negative_mask"].view(-1)
        n_pos = positive_mask.sum()
        combined_mask = positive_mask | negative_mask
        if combined_mask.sum() > 0:
            # This is per anchor loss
            focal_losses = self.focal_loss(cls_predictions, cls_targets)
            # The anchors within thresholds are summed for cumulative class loss
            cls_loss = focal_losses[combined_mask].sum()
        else:
            cls_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

        if n_pos > 0:
            # Filter predictions and targets by positive matches
            pos_reg_predictions = reg_predictions.view(-1, 6)[positive_mask]
            pos_reg_targets = targets_dict["reg_targets"].view(-1, 6)[positive_mask]
            # This gets smooth l1 loss and applies per component weights
            reg_pos_loss = (self.reg_pos_loss(pos_reg_predictions[:, :4],
                                              pos_reg_targets[:, :4]) * self.reg_component_weights[:4]).sum()
            reg_ang_loss = (self.reg_ang_loss(pos_reg_predictions[:, 4:],
                                              pos_reg_targets[:, 4:]) * self.reg_component_weights[4:]).sum()
            reg_loss = reg_pos_loss + reg_ang_loss
        else:
            reg_loss = torch.tensor(0., device=self.device, requires_grad=True)

        # Losses are normalized by the number of positive anchors
        n_pos = torch.clamp(n_pos, min=1)
        cls_loss = cls_loss / n_pos
        reg_loss = reg_loss / n_pos
        total_loss = self.cls_loss_weight * cls_loss + self.reg_loss_weight * reg_loss
        if n_pos == 0:
            total_loss = total_loss * 0.

        return {
            "total_loss": total_loss,
            "cls_loss": cls_loss,
            "reg_loss": reg_loss
        }
