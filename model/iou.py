"""Calculates 2D Intersection over Union (IoU)

The functions in this module calculate IoU between two groups of rotated bounding boxes or between one group of boxes
and anchors. This is done in 2D for bird's eye view.
"""
import torch


def get_axis_aligned_iou(anchors, ground_truth, device):
    """Calculate IoU between anchors and ground truth bounding boxes.

    This computes the IoU between all pairs of anchors and rotated bounding boxes. Rotated boxes are
    approximated using an axis-aligned bounding box.

    Args:
        anchors: torch.Tensor, the shape is (n_anchors, 9). Each anchor is [x, y, size_x, size_y, heading,
            min_x, min_y, max_x, max_y]. The min/max values for x and y describe the four corners of an axis-aligned
            bounding box.
        ground_truth: torch.Tensor, the shape is (number of ground truth boxes or n_gt, 5) and each box is [x, y,
            size_x, size_y, heading].
        device: torch.device, the CPU or CUDA device used for computation.

    Returns:
        torch.Tensor: of shape (n_anchors, n_gt). This is a matrix for all anchor and ground truth pairs. Each entry is
            the IoU score ranging from 0,1.
    """
    n_anchors = anchors.shape[0]
    n_gt = ground_truth.shape[0]
    if n_anchors == 0 or n_gt == 0:
        return torch.zeros((n_anchors, n_gt), device=device)
    # This takes the x and y center coordinates for ground truth. Ground truth format should be
    # [x_center, y_center, size_x, size_y, heading]
    x_gt, y_gt, size_x_gt, size_y_gt, rot_gt = ground_truth.unbind(dim=1)
    x_gt = x_gt.view(1, n_gt)
    y_gt = y_gt.view(1, n_gt)
    size_x_gt = size_x_gt.view(1, n_gt)
    size_y_gt = size_y_gt.view(1, n_gt)
    rot_gt = rot_gt.view(1, n_gt)

    # Anchor corners are pre-computed at creation.
    x_min_anchor_corner = anchors[:, 5].view(n_anchors, 1)
    x_max_anchor_corner = anchors[:, 7].view(n_anchors, 1)
    y_min_anchor_corner = anchors[:, 6].view(n_anchors, 1)
    y_max_anchor_corner = anchors[:, 8].view(n_anchors, 1)

    cos_rot_gt = torch.abs(torch.cos(rot_gt))
    sin_rot_gt = torch.abs(torch.sin(rot_gt))

    # These are half width and half-length after rotation
    half_x_gt = (size_x_gt / 2.) * cos_rot_gt + (size_y_gt / 2.) * sin_rot_gt
    half_y_gt = (size_x_gt / 2.) * sin_rot_gt + (size_y_gt / 2.) * cos_rot_gt

    # Create corners for axis-aligned bounding box containing rotated lidar_box.
    x_min_gt_corner = x_gt - half_x_gt
    x_max_gt_corner = x_gt + half_x_gt
    y_min_gt_corner = y_gt - half_y_gt
    y_max_gt_corner = y_gt + half_y_gt

    iou=calculate_iou_from_corners(
        x_min_anchor_corner,
        x_max_anchor_corner,
        y_min_anchor_corner,
        y_max_anchor_corner,
        x_min_gt_corner,
        x_max_gt_corner,
        y_min_gt_corner,
        y_max_gt_corner)
    return torch.clamp(iou, min=0.0, max=1.0)

def get_iou(box_group_one,box_group_two):
    """This function calculates IoU between two sets of 2D bounding boxes.

    This will compute IoU between two groups of 2D bounding boxes that don't have precomputed corners like the anchors.
    For each group of boxes, the function adds corners for the axis-aligned approximation. This was added for NMS and
    inference evaluation.

    Args:
        box_group_one: torch.Tensor, the shape is (number of boxes in group one, 5) and each box has format [x, y, size_x, size_y,
            heading]
        box_group_two: torch.Tensor, the shape is (number of boxes in group two, 5) and boxes have the same format as
            group one.

    Returns:
        torch.Tensor: a matrix of shape (n_group_one, n_group_two). This is a matrix for all pairings between groups.
            Each entry is the IoU score ranging from 0,1.
    """
    x1=box_group_one[:,0].unsqueeze(1)
    y1=box_group_one[:,1].unsqueeze(1)
    size_x1=box_group_one[:,2].unsqueeze(1)
    size_y1=box_group_one[:,3].unsqueeze(1)
    heading1=box_group_one[:,4].unsqueeze(1)

    x2=box_group_two[:,0].unsqueeze(0)
    y2=box_group_two[:,1].unsqueeze(0)
    size_x2=box_group_two[:,2].unsqueeze(0)
    size_y2=box_group_two[:,3].unsqueeze(0)
    heading2=box_group_two[:,4].unsqueeze(0)

    cos1=torch.abs(torch.cos(heading1))
    sin1=torch.abs(torch.sin(heading1))
    cos2=torch.abs(torch.cos(heading2))
    sin2=torch.abs(torch.sin(heading2))

    half_x1=(size_x1/2.)*cos1+(size_y1/2.)*sin1
    half_y1=(size_x1/2.)*sin1+(size_y1/2.)*cos1
    half_x2=(size_x2/2.)*cos2+(size_y2/2.)*sin2
    half_y2=(size_x2/2.)*sin2+(size_y2/2.)*cos2

    x1_min=x1-half_x1
    x1_max=x1+half_x1
    y1_min=y1-half_y1
    y1_max=y1+half_y1
    x2_min=x2-half_x2
    x2_max=x2+half_x2
    y2_min=y2-half_y2
    y2_max=y2+half_y2
    iou=calculate_iou_from_corners(x1_min,x1_max,y1_min,y1_max,x2_min,x2_max,y2_min,y2_max)
    return torch.clamp(iou, min=0.0, max=1.0)

def calculate_iou_from_corners(x1_min,x1_max,y1_min,y1_max,x2_min,x2_max,y2_min,y2_max):
    """Calculate IoU using corner coordinates from two sets of boxes

    This function calculates axis-aligned IoU between two groups of boxes, using the corners as input. Group one's
    corners have a shape of (n, 1) and group two is (1, m). The intersection is found for the overlap across x and y by
    taking the greater of the minimum corners about an axis, and the lesser of the maximum corners for each box. The
    difference between the two is the overlap about x or y. The product of the x and y overlap is the intersecting area.
    Broadcasting each group results in an (n,m) matrix that includes all pairing across groups. The union is the
    combined area of both boxes in a pairing minus the intersection. Finally, the IoU is the intersection divided by the
    union.

    Args:
        x1_min: torch.Tensor, shape is (number of boxes from group one, 1). Contains float values for minimum values of
            x found in corners from first group.
        x1_max: torch.Tensor, shape is (number of boxes from group one, 1). Contains float values for maximum values of
            x found in corners from first group.
        y1_min: torch.Tensor, shape is (number of boxes from group one, 1). Contains float values for minimum values of
            y found in corners from first group.
        y1_max: torch.Tensor, shape is (number of boxes from group one, 1). Contains float values for maximum values of
            y found in corners from first group.
        x2_min: torch.Tensor, shape is (1, number of boxes from group two). Contains float values for minimum values of
            x found in corners from second group.
        x2_max: torch.Tensor, shape is (1, number of boxes from group two). Contains float values for maximum values of
            x found in corners from second group.
        y2_min: torch.Tensor, shape is (1, number of boxes from group two). Contains float values for minimum values of
            y found in corners from second group.
        y2_max: torch.Tensor, shape is (1, number of boxes from group two). Contains float values for maximum values of
            y found in corners from second group.

    Returns:
        torch.Tensor: shape is (number of boxes in group 1, number of boxes in group 2). Entries are IoU values for
            respective group members.
    """
    # This calculates intersection. As this is axis-aligned, the overlap about x and y are found separately, and the
    # intersecting area is the product of each result. The intersections are clamped to a zero minimum for instances in
    # which there is no intersection. The inputs are of shape (n, 1) and (1,m), broadcasting will produce a matrix of
    # shape (n, m) encompassing all pairings between sets.
    x1_inter = torch.max(x1_min, x2_min)
    x2_inter = torch.min(x1_max, x2_max)
    y1_inter = torch.max(y1_min, y2_min)
    y2_inter = torch.min(y1_max, y2_max)
    x_inter = torch.clamp(x2_inter - x1_inter, min=0)
    y_inter = torch.clamp(y2_inter - y1_inter, min=0)
    intersection = x_inter * y_inter

    # Here we calculate union by summing the box areas and subtracting the intersecting area.
    union = (x1_max - x1_min) * (y1_max - y1_min) + (x2_max - x2_min) * (y2_max - y2_min) - intersection

    # The iou is simply intersection / union. A small value is added to union to avoid 0 or very small values in
    # denominator.
    iou = intersection / (union + 1e-8)
    return torch.clamp(iou, min=0.0, max=1.0)
