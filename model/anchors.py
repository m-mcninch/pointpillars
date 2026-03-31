"""Generate 2D, axis-aligned anchors for use with PointPillars object detection.

This module creates axis-aligned 2D anchors for PointPillars. The anchors are center aligned on the grid and the corners
are precomputed to speed up IoU calculations. Although this is intended to be axis-aligned it would work with other
angles. The heading value is included for calculating heading regression deltas.
"""
import torch


def create_axis_aligned_anchors(
        pillar_size,
        x_min,
        y_min,
        grid_dim,
        anchor_configs,
        anchor_thresholds,
        device
):
    """Function that creates axis-aligned 2D anchors.

    This function generates anchors over a 2D grid covering the detection area. Anchors are created at each location
    using the parameters in anchor_configs. The anchor corners are precomputed to speed up IoU calculations.

    Args:
        pillar_size: float, the size of each cell in the grid in meters. The pillars are assumed to be square.
        x_min: float, the minimum x coordinate of the detection area.
        y_min: float, the minimum y coordinate of the detection area.
        grid_dim: tuple(int), the grid dimensions (height, width).
        anchor_configs: list(dict), the anchor configurations. Each anchor is described by a dictionary with "class",
            "size", and "rotation" keys.
            class: str, the class name.
            size: list(float), contains [size about x-axis, size about y-axis]
            rotation: torch.Tensor, rotation angle in radians. Rotation is counter-clockwise from +x.
        anchor_thresholds: a dictionary for positive and negative assignment thresholds.
            positive: float, threshold to assign positive match using IoU.
            negative: float, threshold to assign positive match using IoU.
        device: torch.device, the CPU or CUDA device used for computation.

    Returns:
        tuple: this contains (anchors, anchor_class_ids, anchor_negative_thresholds).
            anchors: torch.Tensor, shape is (n_anchors, 9). Each anchor is [x, y, size_x, size_y, heading, min_x, min_y,
                max_x,max_y]. Note that the min/max values for x and y define the corners for an axis aligned bounding
                box.
            anchor_class_ids: torch.Tensor, the shape is the number of anchor types across classes and permutations
                and each entry has the respective class id.
            anchor_positive_thresholds: torch.Tensor, the shape is the number of anchor types across classes and
                permutations and each entry is the threshold to make a positive assignment using IoU.
            anchor_negative_thresholds: torch.Tensor, the shape is the number of anchor types across classes and
                permutations and each entry is the threshold to make a negative assignment using IoU.
    """
    # Anchors are oriented about grid centers
    grid_x_edges = torch.arange(grid_dim[1] + 1, dtype=torch.float32, device=device) * pillar_size + x_min
    grid_y_edges = torch.arange(grid_dim[0] + 1, dtype=torch.float32, device=device) * pillar_size + y_min
    grid_x_centers = (grid_x_edges[:-1] + grid_x_edges[1:]) / 2
    grid_y_centers = (grid_y_edges[:-1] + grid_y_edges[1:]) / 2
    y, x = torch.meshgrid(grid_y_centers, grid_x_centers, indexing="ij")
    n_anchors = grid_dim[0] * grid_dim[1] * len(anchor_configs)
    anchors = torch.zeros(n_anchors, 9, device=device)
    anchor_id = 0
    for i in range(grid_dim[0]):
        for j in range(grid_dim[1]):
            x_anchor = x[i, j]
            y_anchor = y[i, j]
            for anchor in anchor_configs:
                size_x, size_y = anchor["size"]
                heading = anchor["rotation"]
                # This section precalculates the corners for axis-aligned anchors. The anchor becomes
                # [x_center, y_center, size_x, size_y, heading, min_x, min_y,max_x, max_y].
                cos_heading=torch.abs(torch.cos(heading))
                sin_heading=torch.abs(torch.sin(heading))
                half_x=(size_x/2.)*cos_heading+(size_y/2.)*sin_heading
                half_y=(size_x/2.)*sin_heading+(size_y/2.)*cos_heading

                anchor_min_x = x_anchor-half_x
                anchor_max_x = x_anchor+half_x
                anchor_min_y = y_anchor-half_y
                anchor_max_y = y_anchor+half_y
                anchors[anchor_id] = torch.tensor([
                    x_anchor,
                    y_anchor,
                    size_x,
                    size_y,
                    heading,
                    anchor_min_x,
                    anchor_min_y,
                    anchor_max_x,
                    anchor_max_y], device=device)
                anchor_id += 1

    n_anchors_location = len(anchor_configs)
    anchor_class_ids = torch.zeros(n_anchors_location, dtype=torch.long,device=device)
    anchor_positive_thresholds = torch.zeros(n_anchors_location, dtype=torch.float32,device=device)
    anchor_negative_thresholds = torch.zeros(n_anchors_location, dtype=torch.float32,device=device)
    classes = list(anchor_thresholds.keys())
    for i, anchor_config in enumerate(anchor_configs):
        anchor_class = anchor_config["class"]
        if anchor_class in classes:
            anchor_class_ids[i] = classes.index(anchor_class)
        else:
            anchor_class_ids[i] = -1
        anchor_positive_thresholds[i] = anchor_thresholds[anchor_class]["positive"]
        anchor_negative_thresholds[i] = anchor_thresholds[anchor_class]["negative"]

    return anchors, anchor_class_ids, anchor_positive_thresholds, anchor_negative_thresholds
