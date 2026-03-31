"""PointPillars Object Detection model

This is an implementation of the PointPillars architecture by Lang et al. It performs object detection by grouping the
point cloud in vertical columns, or pillars, and converting to a BEV pseudo-image that work efficiently with standard
2D convolutions. The four components are: PillarNet, PillarBackbone, PillarNeck, and PillarHead.

References:
    Lang, A. H., Vora, S., Caesar, H., Zhou, L., Yang, J., & Beijbom, O. (2019). Pointpillars: Fast encoders for object
    detection from point clouds. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition
    (pp. 12697-12705).
"""
import math

import torch
import torch.nn as nn


class PillarNet(nn.Module):
    """Network that converts pillar features to a pseudo-image.

    The point cloud is preprocessed with additional features (pillar offsets and distance to cluster mean) and assigned
    corresponding pillar coordinates. This is the input to this network which applies a linear layer, batchnorm, and
    ReLU, followed by max pooling for the points in each pillar. The result is cast, or scattered, to a 2D grid to
    create the pseudo-image.

    Args:
        device: torch.device, the CPU or CUDA device used for computation
        n_input features: int, the number of input features for each point. This defaults to 10, which are:
            x
            y
            z
            intensity
            elongation
            distance along x from the mean of points in the pillar cluster
            distance along y from the mean of points in the pillar cluster
            distance along z from the mean of points in the pillar cluster
            distance along x from the geometric center of the pillar
            distance along y from the geometric center of the pillar
        n_output_features: int, the number of output features for each pillar. This defaults to 64

    Attributes:
        linear: nn.Linear, the linear transformation
        batch_norm: nn.BatchNorm1d, batch normalization
        relu: nn.ReLU, reLU activation
    """
    def __init__(self, device, n_input_features=10, n_output_features=64):
        super().__init__()
        self.n_input_features = n_input_features
        self.n_output_features = n_output_features
        self.linear = nn.Linear(self.n_input_features, self.n_output_features, bias=False)
        self.batch_norm = nn.BatchNorm1d(self.n_output_features, eps=1e-3, momentum=0.1)
        self.relu = nn.ReLU(inplace=True)
        self.device = device
        nn.init.xavier_uniform_(self.linear.weight, gain=1.0)
        nn.init.constant_(self.batch_norm.weight, 1.0)
        nn.init.constant_(self.batch_norm.bias, 0.0)

    def forward(self, pillar_features, pillar_coors, batch_size, spatial_config):
        '''This is the forward pass to convert the input pillar features to a pseudo-image.

        Args:
            pillar_features: torch.Tensor, pillar features of shape [n_pillars, max_points_per_pillar, n_features]
            pillar_coors: torch.Tensor, pillar coordinates of shape [n_pillars, 3]. Each pillar's coordinates are of
                form [batch_idx, y_coord, x_coord]
            batch_size: int, samples per batch
            spatial_config: tuple, the grid dimensions [height, width]

        Returns:
            torch.Tensor: the pseudo-image(s) of shape [batch_size, n_output_features, height, width]
        '''
        height = spatial_config[0]
        width = spatial_config[1]
        if pillar_features.shape[0] == 0:
            return torch.zeros((batch_size, self.n_output_features, height, width), dtype=torch.float32,
                               device=self.device)
        n_pillars, n_points, n_channels = pillar_features.shape
        channel_features = pillar_features.reshape(-1, n_channels)
        channel_features = self.relu(self.batch_norm(self.linear(channel_features)))
        pillar_features = channel_features.view(n_pillars, n_points, self.n_output_features)
        max_pillar_features = torch.max(pillar_features, dim=1)[0]
        pseudoimg = torch.zeros((batch_size, self.n_output_features, height, width), dtype=pillar_features.dtype,
                                device=self.device)
        if len(max_pillar_features) > 0:
            pillar_coors = pillar_coors.long()
            batch_inds = pillar_coors[:, 0]
            y_inds = pillar_coors[:, 1]
            x_inds = pillar_coors[:, 2]
            mask = ((batch_inds >= 0) & (batch_inds < batch_size) & (y_inds >= 0) & (y_inds < height) & (
                    x_inds >= 0) & (
                            x_inds < width))
            if mask.any():
                batch_inds = batch_inds[mask]
                y_inds = y_inds[mask]
                x_inds = x_inds[mask]
                features_p_max = max_pillar_features[mask]
                pseudoimg[batch_inds, :, y_inds, x_inds] = features_p_max
        return pseudoimg


class PillarBackbone(nn.Module):
    '''2D CNN backbone to extract features from the pseudo-image.

    The backbone runs 2D convolution, batchnorm, and ReLU repeatedly using nn.Sequential. This is done with increasing
    strides to captures multi-scale features.

    Args:
        in_channels: int, the number of input channels
        out_channels: list(int), the number of output channels in each block
        layers: list(int), the number of convolutional layers in each block
        strides: list(int), the stride for the initial convolution in each block

    Returns:
        tuple(torch.Tensor): the features at each scale
    '''

    def __init__(self, in_channels, out_channels, layers, strides):
        super().__init__()
        self.blocks = nn.ModuleList()
        in_channels = [in_channels] + out_channels[:-1]
        for i, layer in enumerate(layers):
            block = []
            block.extend([nn.Conv2d(in_channels[i], out_channels[i], 3, stride=strides[i], padding=1,
                                    bias=False),
                          nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.1),
                          nn.ReLU(inplace=True)])
            for j in range(layers[i] - 1):
                block.extend([nn.Conv2d(out_channels[i], out_channels[i], 3, stride=1, padding=1,
                                        bias=False),
                              nn.BatchNorm2d(out_channels[i], eps=1e-3, momentum=0.1),
                              nn.ReLU(inplace=True)])
            self.blocks.append(nn.Sequential(*block))
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    # forward pass returns features at each stride
    def forward(self, x):
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        return tuple(features)


class PillarNeck(nn.Module):
    """The Feature Pyramid Network that fuses multi-scale features.

    The neck upsamples features to a matching resolution using transposed convolutions. It uses blocks of either Conv2D
    if the stride is 1, or ConvTranspose2D for larger strides that need to be upsampled, followed by batchnorm and ReLU.
    The results are concatenated to create a multi-scale representation.

    Args:
        in_channels: list(int), the input channels for each features scale
        out_channels: list(int), output channels at each scale
        strides: list(int), upsampling for each scale

    Returns:
        torch.Tensor: the concatenated multi-scale features of shape [batch, the sum of the out_channels, height, width]
    """
    def __init__(self, in_channels, out_channels, strides):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i, (in_channel, out_channel, stride) in enumerate(zip(in_channels, out_channels, strides)):
            if stride == 1:
                block = nn.Sequential(nn.Conv2d(in_channel, out_channel, 1, bias=False),
                                      nn.BatchNorm2d(out_channel, eps=1e-3, momentum=0.1),
                                      nn.ReLU(inplace=True))
            else:
                block = nn.Sequential(
                    nn.ConvTranspose2d(in_channel, out_channel, kernel_size=stride, stride=stride, bias=False),
                    nn.BatchNorm2d(out_channel, eps=1e-3, momentum=0.1),
                    nn.ReLU(inplace=True))
            self.blocks.append(block)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x):
        upsampled = []
        for map, block in zip(x, self.blocks):
            upsampled.append(block(map))
        return torch.cat(upsampled, dim=1)


class PillarHead(nn.Module):
    """The detection head that performs classification and bounding box regression.

    The detection head is styled after RetinaNet and uses three sequences of 2D convolution, batchnorm, and ReLU.
    A default dropout of 0.1 is used to avoid overfitting. There is an anchor-based classification head and a regression
    head for bounding boxes. The predictions are restricted to the bird's eye plane (XY) and Z is skipped. Sine and
    cosine are used with the heading during regression to capture the direction, in lieu of an additional head like
    the original paper.

    Args:
        in_channels: int, the input channels from the neck. This is the sum of all features across scales after
            concatenating
        n_classes: int, the number of object classes to detect
        n_anchors: int, the number of anchors at each location on the grid

    Returns:
        dict: the detection head output is a dictionary with two keys
            "cls": torch.Tensor, the classification logits with shape [batch, n_anchors*n_classes,H,W]
            "reg": torch.Tensor, the regression deltas for each anchor are [dx, dy, dsize_x, dsize_y, sin(dheading),
                cos(dheading)] with shape [batch, n_anchors*6, H, W]

    References:
        Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In
        Proceedings of the IEEE international conference on computer vision (pp. 2980-2988).
    """
    def __init__(self, in_channels, n_classes, n_anchors):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channels, 256, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(256, eps=1e-3, momentum=0.1),
                                  nn.ReLU(inplace=True),
                                  nn.Conv2d(256, 256, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(256, eps=1e-3, momentum=0.1),
                                  nn.ReLU(inplace=True),
                                  nn.Conv2d(256, 256, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(256, eps=1e-3, momentum=0.1),
                                  nn.ReLU(inplace=True),
                                  nn.Dropout(p=0.1))
        self.cls_head = nn.Conv2d(256, n_anchors * n_classes, 1)
        self.reg_head = nn.Conv2d(256, n_anchors * 6, 1)
        # Assumes 1% of anchors are positive
        prior = 0.01
        bias = -math.log((1 - prior) / prior)
        nn.init.normal_(self.cls_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.cls_head.bias, bias)
        nn.init.normal_(self.reg_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.reg_head.bias, 0.0)

    def forward(self, x):
        features = self.conv(x)
        return {'cls': self.cls_head(features), 'reg': self.reg_head(features)}


class PointPillars(nn.Module):
    """The complete PointPillars model using the PillarNet, PillarBackbone, PillarNeck, and PillarHead classes.

    This class manages the pipeline to take point cloud input and output classification and bounding box predictions.
    The steps are 1) Convert point cloud to pillars and encode features 2) Subsample pillars if over threshold 3)
    Create pseudo-image with PillarNet 4) Extract features with PillarBackbone 5) Upsample and fuse features with
    PillarNeck 6) Create prediction logits and bounding box regression deltas with PillarHead.

    Args:
        n_input_features: int, the number of input features for each point. The default is 10.
        n_classes: int, the number of classes detectable by the model.
        n_anchors: int, the number of anchors at each location on the grid.
        x_min: float, the minimum detection range in meters along the x-axis.
        x_max: float, the maximum detection range in meters along the x-axis.
        y_min: float, the minimum detection range in meters along the y-axis.
        y_max: float, the maximum detection range in meters along the y-axis.
        pillar_size: float, size of a single pillar in meters. A pillar is assumed to be square.
        max_points_pillar: int, the maximum points allowed in a single pillar.
        max_pillars: int, the maximum total pillars allowed within detection range.
        strides: list(int), the downsampling strides for the backbone.
        pillar_subsample_block_size: int, the number of pillars on one side of a square block used for subsampling. The
            grid is broken into blocks of this size and data is pulled from within each block first to ensure coverage.
        include_intensity: bool, whether to include the LiDAR intensity data.
        include_elongation: bool, whether to include the LiDAR elongation data.
        intensity_norm: the normalization factor for intensity. Results are clamped to 0,1 so any values greater than
            unity are reduced to 1.
        elongation_norm: the normalization factor for elongation. Results are clamped to 0,1 so any values greater than
            unity are reduced to 1.
        device: torch.device, the CPU or CUDA device used for computation

    Raises:
        ValueError: grid dimensions aren't evenly divisible by pillar_size
        ValueError: subsample_block_size is larger than the grid
        ValueError: grid_dimensions aren't a multiple of all strides

    Returns:
        dict: the detection head output which is a dictionary with "cls" and "reg" keys.
    """
    def __init__(
            self,
            n_input_features,
            n_classes,
            n_anchors,
            x_min, x_max,
            y_min, y_max,
            pillar_size,
            max_points_pillar,
            max_pillars,
            strides,
            pillar_subsample_block_size,
            include_intensity,
            include_elongation,
            intensity_norm,
            elongation_norm,
            device):
        super().__init__()

        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.pillar_size = pillar_size
        # Check that pillar_size is a multiple of grid size:
        if not math.isclose((self.x_max - self.x_min) / self.pillar_size,
                            round((self.x_max - self.x_min) / self.pillar_size)) or not math.isclose(
            (self.y_max - self.y_min) / self.pillar_size, round((self.y_max - self.y_min) / self.pillar_size)):
            raise ValueError(
                f"The pillar_size {self.pillar_size} must be an exact multiple of grid dimensions about x and y. "
                f"Current sizes: x_max-x_min={self.x_max - self.x_min} and y_max-y_min={self.y_max - self.y_min}.")
        self.max_points_pillar = max_points_pillar
        self.max_pillars = max_pillars
        self.strides = strides
        self.pillar_subsample_block_size = pillar_subsample_block_size
        self.include_intensity = include_intensity
        self.include_elongation = include_elongation
        self.intensity_norm = intensity_norm
        self.elongation_norm = elongation_norm
        self.device = device
        self.grid_x = round((self.x_max - self.x_min) / self.pillar_size)
        self.grid_y = round((self.y_max - self.y_min) / self.pillar_size)
        # Check that we're not setting the subsample dimensions larger than the actual grid.
        if (self.grid_x < self.pillar_subsample_block_size) or (self.grid_y < self.pillar_subsample_block_size):
            raise ValueError(
                f"Subsample block size must be smaller than grid size. "
                f"Current values: grid_x={self.grid_x}, grid_y={self.grid_y}, subsample_block_size="
                f"{self.pillar_subsample_block_size}")
        self.subsample_grid_x = self.grid_x // self.pillar_subsample_block_size
        self.subsample_grid_y = self.grid_y // self.pillar_subsample_block_size
        self.subsample_block_x_size = self.grid_x / self.subsample_grid_x
        self.subsample_block_y_size = self.grid_y / self.subsample_grid_y
        self.target_points_block = max(1, self.max_pillars // (self.subsample_grid_x * self.subsample_grid_y))
        self.block_x_edges = []
        # The subsample grid is created here. This is used to reduce pillar count to max_pillars
        # value if needed. Edges in pillar coordinates are defined and used in regions that can
        # be masked to ensure sampling occurs throughout roi. The subsample blocks dimensions
        # are the number of pillars along x or y in a region.
        for block in range(self.subsample_grid_x):
            x_init = int(self.subsample_block_x_size * block)
            if block == self.subsample_grid_x - 1:
                x_end = self.grid_x
            else:
                x_end = int((block + 1) * self.subsample_block_x_size)
            self.block_x_edges.append((x_init, x_end))
        self.block_y_edges = []
        for block in range(self.subsample_grid_y):
            y_init = int(self.subsample_block_y_size * block)
            if block == self.subsample_grid_y - 1:
                y_end = self.grid_y
            else:
                y_end = int((block + 1) * self.subsample_block_y_size)
            self.block_y_edges.append((y_init, y_end))

        # This checks that our grid is a multiple of all strides and generates upsample strides for neck.
        cumulative_stride = 1
        upsample_strides = []
        for stride in strides:
            upsample_strides.append(cumulative_stride)
            cumulative_stride *= stride

        if self.grid_x % cumulative_stride > 1e-8 or self.grid_y % cumulative_stride > 1e-8:
            raise ValueError(
                "Grid must be a multiple of all strides."
                f"Suggestion: adjust grid size from {self.grid_x}x{self.grid_y} to multiples of {cumulative_stride}."
            )

        self.pillar_net = PillarNet(device, n_input_features, n_output_features=64)
        self.pillar_backbone = PillarBackbone(in_channels=64, out_channels=[128, 128, 256], layers=[3, 5, 5],
                                              strides=strides)
        self.pillar_neck = PillarNeck(in_channels=[128, 128, 256], out_channels=[128, 128, 128],
                                      strides=upsample_strides)
        self.pillar_head = PillarHead(in_channels=384, n_classes=n_classes, n_anchors=n_anchors)

    def subsample_pillars(self, pillar_keys, inv_inds, points):
        """Subsample pillars to bring total below assigned maximum.

        This method samples from the point cloud in two stages. First, it randomly samples from each spatial block in an
        effect to arrive at maximum, uniform density while reaching the max_pillars value. As the density isn't uniform
        in a point cloud and will decrease at range, this will likely result in less than the maximum allowable pillars.
        The second stage then randomly samples the remaining pillars up to the cap.

        Args:
            pillar_keys: torch.Tensor, the flattened pillar grid indices.
            inv_inds: torch.Tensor, inverse indices that map points to their assigned pillars.
            points: torch.Tensor, the point features.

        Returns:
            tuple: (n_pillars, pillar_keys, inv_inds, points) after subsampling.
        """
        n_pillars = len(pillar_keys)
        x_inds = pillar_keys % self.grid_x
        y_inds = pillar_keys // self.grid_x
        valid_pillars_inds = torch.arange(n_pillars, device=self.device)
        selected_pillars = []
        remaining_pillars = []
        # The first pass samples from each section (:block) of the grid, up to the maximum pillars/total number
        # of blocks. We're targeting uniform density in the first pass. Pillars within a spatial block are selected
        # randomly, and pillars in excess of the uniform density count are added to remaining pillars pile
        # that is sampled from in the second pass.
        for block_y in range(self.subsample_grid_y):
            for block_x in range(self.subsample_grid_x):
                block_mask = ((x_inds[valid_pillars_inds] >= self.block_x_edges[block_x][0]) &
                              (x_inds[valid_pillars_inds] < self.block_x_edges[block_x][1]) &
                              (y_inds[valid_pillars_inds] >= self.block_y_edges[block_y][0]) &
                              (y_inds[valid_pillars_inds] < self.block_y_edges[block_y][1]))
                block_pillars = valid_pillars_inds[block_mask]
                if len(block_pillars) > 0:
                    pillarperm = torch.randperm(len(block_pillars), device=self.device)
                    n_min_pillars_block = min(self.target_points_block, len(block_pillars))
                    selected_pillars.append(block_pillars[pillarperm[:n_min_pillars_block]])
                    if len(block_pillars) > n_min_pillars_block:
                        remaining_pillars.append(block_pillars[pillarperm[n_min_pillars_block:]])
        if len(selected_pillars) > 0:
            selected_pillars = torch.cat(selected_pillars)
        else:
            selected_pillars = torch.empty(0, dtype=torch.long, device=self.device)
        # If the number of selected pillars is below the max allowable (almost certain), then we randomly
        # sample from the remaining pillars up to the cap.
        if len(selected_pillars) < self.max_pillars and len(remaining_pillars) > 0:
            remaining_pillars = torch.cat(remaining_pillars)
            pillar_count_remaining = self.max_pillars - len(selected_pillars)
            pillar_count_remaining = min(pillar_count_remaining, len(remaining_pillars))
            pillarperm = torch.randperm(len(remaining_pillars), device=self.device)[:pillar_count_remaining]
            final_pillars = torch.cat([selected_pillars, remaining_pillars[pillarperm]])
        else:
            final_pillars = selected_pillars

        valid_mask = torch.zeros(n_pillars, dtype=torch.bool, device=self.device)
        valid_mask[final_pillars] = True

        # Some pillars have been dropped, so the indices are remapped for to the final list
        index_remap = torch.full((n_pillars,), -1, device=self.device, dtype=torch.long)
        index_remap[valid_mask] = torch.arange(len(final_pillars), device=self.device)
        points_mask = index_remap[inv_inds] >= 0
        points = points[points_mask]
        inv_inds = index_remap[inv_inds[points_mask]]
        pillar_keys = pillar_keys[final_pillars]
        n_pillars = len(pillar_keys)
        return n_pillars, pillar_keys, inv_inds, points

    def create_pillars(self, points):
        """Converts the point cloud to pillars with additional features.

        This method converts the point cloud by 1) grouping points in pillars based on xy (bird's eye) coordinates 2)
        Filtering points outside of region-of-interest (ROI) 3) Subsampling pillars, if needed, to within max_pillars
        threshold 4) Reduce points in each pillar to max_points_pillar 5) Calculate and add features to each point. The
        final features for a given points are xyz coordinates, normalized intensity and elongation, xyz offsets from the
        mean of all points in the pillar, and xy offsets from the geometric center of the pillar.

        Args:
            points: torch.Tensor, the input points of shape [n_points, 6). Each point contains [batch_idx,x,y,z,
                intensity, elongation].
        Returns:
            tuple: (pillar_features,pillar_coordinates)
                pillar_features: shape of [n_pillars, max_points_pillar, 10] with each point containing features
                described in step 5.
                pillar_coordinates: shape of [n_pillars, 3] each pillar has [batch_idx,y_grid,x_grid] describing the
                    geometric center on the grid.
        """
        if len(points) == 0:
            return (torch.zeros((0, self.max_points_pillar, 9), device=self.device),
                    torch.zeros((0, 3), dtype=torch.long, device=self.device))
        batch_ids = points[:, 0].long()

        batch_pillar_features = []
        batch_pillar_coordinates = []
        for batch_idx in torch.unique(batch_ids):
            batch_points = points[batch_ids == batch_idx]
            mask = ((torch.isfinite(batch_points).all(dim=1)) & (batch_points[:, 1] >= self.x_min) &
                    (batch_points[:, 1] <= self.x_max) & (batch_points[:, 2] >= self.y_min) &
                    (batch_points[:, 2] <= self.y_max))
            if not mask.any():
                batch_pillar_features.append(
                    torch.zeros((0, self.max_points_pillar, 10), dtype=points.dtype, device=self.device))
                batch_pillar_coordinates.append(torch.zeros((0, 3), dtype=torch.long, device=self.device))
                continue
            valid_points = batch_points[mask]
            x_inds = torch.clamp(((valid_points[:, 1] - self.x_min) / self.pillar_size).long(), 0, self.grid_x - 1)
            y_inds = torch.clamp(((valid_points[:, 2] - self.y_min) / self.pillar_size).long(), 0, self.grid_y - 1)
            # Create pillar keys, reversible with modulo (x) and // (y)
            pillar_keys = y_inds * self.grid_x + x_inds
            pillar_keys, inv_inds = torch.unique(pillar_keys, return_inverse=True)
            n_pillars = len(pillar_keys)
            valid_pillars = torch.arange(n_pillars, device=self.device)
            # Reduce pillars to max count.
            if n_pillars > self.max_pillars and self.max_pillars is not None:
                n_pillars, pillar_keys, inv_inds, valid_points = self.subsample_pillars(pillar_keys,
                                                                                        inv_inds,
                                                                                        valid_points)
            pillar_x_inds = pillar_keys % self.grid_x
            pillar_y_inds = pillar_keys // self.grid_x
            pillar_coordinates = torch.stack(
                [torch.full((n_pillars,), batch_idx, dtype=torch.long, device=self.device), pillar_y_inds,
                 pillar_x_inds], dim=1)
            batch_pillar_coordinates.append(pillar_coordinates)
            pillar_features = torch.zeros((n_pillars, self.max_points_pillar, 10), dtype=points.dtype,
                                          device=self.device)

            if n_pillars > 0:
                # These are the geometric centers of the active pillars in the grid.
                pillar_centers_x = (pillar_x_inds.float() + 0.5) * self.pillar_size + self.x_min
                pillar_centers_y = (pillar_y_inds.float() + 0.5) * self.pillar_size + self.y_min
                sorted_inds = torch.argsort(inv_inds)
                sorted_pillar_ids = inv_inds[sorted_inds]
                points_pillar = torch.bincount(sorted_pillar_ids, minlength=n_pillars)
                pillar_offsets = torch.cat(
                    [torch.zeros(1, dtype=torch.long, device=self.device), torch.cumsum(points_pillar[:-1], dim=0)])
                in_pillar_ids = torch.arange(len(sorted_pillar_ids), device=self.device) - pillar_offsets[
                    sorted_pillar_ids]

                # Using the in pillar ids, a mask is created to trim points over the threshold.
                valid_mask = in_pillar_ids < self.max_points_pillar
                if valid_mask.any():
                    sorted_inds = sorted_inds[valid_mask]
                    pillar_ids = inv_inds[sorted_inds]
                    in_pillar_ids = in_pillar_ids[valid_mask]
                    valid_points = valid_points[sorted_inds]

                    # This calculates the mean  of the points cluster within a pillar.
                    pillar_means = torch.scatter_reduce(
                        input=torch.zeros(n_pillars, 3, device=self.device),
                        dim=0,
                        index=pillar_ids.unsqueeze(1).expand(-1, 3),
                        src=valid_points[:, 1:4],
                        reduce="mean",
                        include_self=False
                    )
                    pillar_mean_x = pillar_means[:, 0]
                    pillar_mean_y = pillar_means[:, 1]
                    pillar_mean_z = pillar_means[:, 2]

                    # Fill raw xyz values to pillar features
                    pillar_features[pillar_ids, in_pillar_ids, 0:3] = valid_points[:, 1:4]

                    # Adds intensity and elongation if included by applying user set normalization factors and clamping
                    # to 0,1.
                    if self.include_intensity:
                        pillar_features[pillar_ids, in_pillar_ids, 3] = torch.clamp(
                            valid_points[:, 4] / self.intensity_norm, 0., 1.)
                    if self.include_elongation:
                        pillar_features[pillar_ids, in_pillar_ids, 4] = torch.clamp(
                            valid_points[:, 5] / self.elongation_norm, 0., 1.)

                    # The next three features are x,y,z distances from the mean values of the points within a cluster.
                    pillar_features[pillar_ids, in_pillar_ids, 5] = valid_points[:, 1] - pillar_mean_x[pillar_ids]
                    pillar_features[pillar_ids, in_pillar_ids, 6] = valid_points[:, 2] - pillar_mean_y[pillar_ids]
                    pillar_features[pillar_ids, in_pillar_ids, 7] = valid_points[:, 3] - pillar_mean_z[pillar_ids]

                    # The last two features are the x,y distances from the geometric center of the pillar
                    pillar_features[pillar_ids, in_pillar_ids, 8] = valid_points[:, 1] - pillar_centers_x[pillar_ids]
                    pillar_features[pillar_ids, in_pillar_ids, 9] = valid_points[:, 2] - pillar_centers_y[pillar_ids]
            batch_pillar_features.append(pillar_features)
        if batch_pillar_features:
            return torch.cat(batch_pillar_features, dim=0), torch.cat(batch_pillar_coordinates, dim=0)
        else:
            return torch.zeros((0, self.max_points_pillar, 10), device=self.device), torch.zeros((0, 3),
                                                                                                 dtype=torch.long,
                                                                                                 device=self.device)

    def forward(self, points, batch_size):
        pillar_features, pillar_coordinates = self.create_pillars(points)
        pseudoimg = self.pillar_net(pillar_features, pillar_coordinates, batch_size, (self.grid_y, self.grid_x))
        backbone_features = self.pillar_backbone(pseudoimg)
        neck_features = self.pillar_neck(backbone_features)
        predictions = self.pillar_head(neck_features)
        return predictions
