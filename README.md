# PointPillars

A PyTorch implementation of PointPillars: Fast Encoders for Object Detection from Point Clouds (Lang et al). This performs 3D object detection and is primarily intended for use with Waymo Open Dataset v2.

## License Information

This code was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use, available at <https://waymo.com/open/terms/>, and your access and use of such work are governed by the terms and conditions therein.

Any code that loads or evaluates Waymo data, as well as the included checkpoint, are subject to the Waymo license linked above. This restricts usage to non-commercial applications. Other code, such as the model architecture, are free to use under the MIT license.

## About

The principle idea of PointPillars is to convert 3D spatial data to a grid comprised of pillars. This allows the data to be represented as a pseudo-image compatible with 2D convolutions and fast object detection.

### Architecture

The primary model components:
* PointPillars: manages the pipeline, converts point cloud input to pillar representation. The conversion sorts points into a grid and adds features describing the the distances to the mean point cluster center and geometric pillar center. The preprocessing also cuts pillar and point counts down to a predefined threshold to maintain speed and, ideally, even data distribution across the region of interest. The forward pass manages input/output across the four components below.
* PillarNet: converts the input pillar representation to a pseudo-image. This involves running a linear layer, batch norm, and relu to encode the 10 channel input.
* PillarBackbone: extracts multi-scale features. The grid is downsampled across three strides and feature extraction is using 2D convolutions, batch norm, and relu.
* PillarNeck: creates a multi-scale representation of the features extracted from the backbone. This uses a transposed convolution to upsample, batch norm, and relu. The results are concatenated and returned for the detection head.
* PillarHead: detection head for classification and bounding box regression, styled after RetinaNet (Lin et al.). Runs three blocks with 2D convolutions, batch norm, and relu. Returns the classification logits for each anchor/class and regression deltas for bounding boxes. The direction for a box is found by taking sin and cos of the heading delta. This is in contrast to the original paper that uses an additional direction head.  Detections are restricted to the bird's eye XY plane.

### Loss

For classification, focal loss (Lin et al.) is used to correct for class imbalance. 

$$FL(p_t)=-\alpha (1-p_t)^\gamma log(p_t)$$

Where:

$p_t$ = probability for a class. \
$\gamma$ = variable focusing parameter. \
$\alpha$ = class-specific weighting. 

The default values use a gamma of 1.5 (down from 2.0 used in the PointPillars paper) and alpha of 0.25 for each class. These could likely be dialed in better with additional testing.

Smooth L1 is used for regression position and dimension loss, with a beta of 0.2, and the angle loss is MSE. There are per-component weights for regression loss that default to 1.0, save the heading which is scaled down by 0.2.

The regression and classification losses are weighted (2.0 and 1.0, respectively) and normalized by the total number of positive anchors. The total loss, finally, is simply the sum of the final classification and regression losses.

### Anchors

All anchors are axis aligned with rotations specified as 0 or 1.5708 radians. There are four sizes for vehicle anchors to cover a wide variance in the labels, with the dimensions selected using a Gaussian Mixture model with the full dataset. The pedestrian and cyclist classes are simply the mean values from ground truth. The default anchors are:
* Small Vehicle: 2.89 m x 1.35 m, motorcycles/compacts.
* Medium Vehicle: 4.59 m x 2.07 m, mid-sized SUV/sedan.
* Large Vehicle: 5.71 m x 2.40, pickup truck.
* Very Large Vehicle: 10.51 m x 3.11 m, bus/semi.
* Cyclist: 1.76 m x 1.60 m.
* Pedestrian: 0.91 m x 0.86 m.

### Training Setup

The scheduler for training is OneCycleLR with cosine annealing. The learning rate is conservative and peaks at 0.001. The optimizer is straightforward: AdamW with a 0.001 weight decay. Gradient clipping is used with a max norm of 35.0 and torch's automatic mixed precision is enabled. Tuning this thing has been a challenge, and there is room for improvement. The training epochs are defaulted to 60, as this was when overfitting began when running training out to 100 epochs. It would be wise to increase the max epochs if tuning and also run the evaluation script at different stages to better understand performance evolution. Due to an obsessive fear of losing work, the code will save every epoch when training. A checkpoint is a little under 80MB, so this isn't a terrible strain on storage.

### Pretrained Checkpoint

A pretrained checkpoint is included in the checkpoints folder: pointpillars_waymo_40x30.pth. Note that use of this checkpoint is restricted by the Waymo license mentioned above.

## Requirements

* Python 3.9+
* PyTorch 2.0+ (recommended with CUDA support)
* CUDA 12.1
* Ubuntu 24.04 (should work on other versions)

## Installation

1. Clone the repo:
```
git clone pointpillars.git
```

2. Install PyTorch and torchvision with CUDA 12.1. This will speed up training, unless it's preferred to wait for the heat death of the universe. Get CUDA here: <https://developer.nvidia.com/cuda-12-1-0-download-archive>. Install torch:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

3. Install additional requirements:
```
pip install -r requirements.txt
```

4. Prepare dataset. This was written for Waymo Open Dataset v2, although the model and training script could be adapted for other datasets. The dataset must be converted to pickle files using the instructions found here: <https://github.com/m-mcninch/waymo-open-dataset-v2-converter>. The dataset should have the following structure when done:

<pre>
├── dataset_dir/
    ├── {context}/ #10017090168044687777_6380_000_6400_000, for example.
        ├── metadata.pkl
        ├── lidar/
            ├── {1-5}/ #laser name
                ├── return1/
                    ├── xxx.pkl # Each file is a single frame for that sensor.
                ├── return2/
                    ├── xxx.pkl
        ├── lidar_box/
            ├── xxx.pkl
        ├── lidar_calibration/ 
            ├── calibration.pkl # There is one calibration file for each context.
        ├── camera_image/
            ├── {1-5}/ # camera id
                ├── xxx.pkl
        ├── camera_calibration/ 
            ├── calibration.pkl
        ├── camera_box/
            ├── {1-5}/
                ├── xxx.pkl
        ├── camera_segmentation/
            ├── {1-5}/
                ├── xxx.pkl
        ├── vehicle_pose/
            ├── xxx.pkl
</pre>

5. Update the dataset path in config/pillars.yaml. In the yaml, this is under paths->dataset_dir. Change the string to the root for the dataset, ignoring the split ("training","test","validation").

```
paths:
  dataset_dir: "/path/to/pickle/data" # Change string to your dataset root directory
```
 
## Configuration
 
The training parameters are located in config/pillars.yaml. Some of the primary options are:
* **model/grid**: these are the limits in meters about each axis (x_min,x_max,y_min, etc.). Setting any value to null will remove restrictions on that parameter. The default is +40.96 m range along x (forward) and +-15.36 m along y (lateral), with the z axis data unbounded. This is fairly short range and can be extended with Waymo data up to 75 m. If something like Kitti is being adapted, that has a range out to 120 m but is generally capped at 80 m.
* **model/grid/pillar_size**: the size of each square pillar in the grid (in meters). Note that the region of interest's dimensions must be evenly divisible by this value. The default 0.16 m pillar size with a 40.96 m x 30.72 m region leads to grid dimensions of 256x192.
* **points/max_points_pillars**: defaults to 32. Any additional points contained within a single pillar will be trimmed.
* **points/max_pillars**: this is the maximum number of active pillars in the grid. The default is 24000 which is double the amount of pillars in the original paper. It is unlikely that the cap will be hit at default range. This can be reduced for a speed up and reduction in memory usage. If pillars have to be cut the code will break the grid into sub-grids and sample from each to ensure coverage.
* **detection/classes**. The default is "pedestrian","cyclist", and "vehicle", which excludes the "sign" class from Waymo's labels.
* **anchors**: each anchor description contains the class name, dimensions about x and y in meters, and rotation in radians. This uses axis aligned anchors so rotations should be restricted to 0. and 1.5708. There are four different sizes for vehicles that were selected using a Gaussian Mixture Model to cover the large range in dimensions.
* **anchor_thresholds**: each class has a positive value, which is the IoU score needed to match a box to the anchors, and a negative value to reject the match. Any score between the two is considered ambiguous and won't contribute to loss.
* **training_settings/batch_size**: the samples in each batch for training. The default is 12, which will work with only 8 GB VRAM, but changing other settings can alter memory usage. A little caution would be wise when decreasing this value, as batch norm can be unstable with smaller sizes.
* **training_settings/epochs**: total number of passes through the training dataset. Defaults to 60.
* **lidar_augmentation_options**: this is the augmentation used in training. The options apply to y-flip, rotation, scaling, translation, noise, and point shuffling. Each has a boolean indicating whether to apply the augmentation, along with a probability (0.-1.) value for the likelihood of it occurring if true. The additional values will relate to min/max magnitudes or noise deviation. All units are in meters and radians, save the noise entries. These are standard deviation values for intensity, elongation, and position normal distributions that are randomly sampled and added to the data.

## Training

To begin training use the following:
```bash
python train_pillars.py --config_path config/pillars.yaml
```

To start from the most recent checkpoint in the output directory:
```bash
python train_pillars.py --config_path config/pillars.yaml --resume
```

The default output directory is the checkpoints folder, although this can be changed in the yaml settings. The naming convention is epoch_x.pth, where x is the completed epoch number. When resuming, the output directory is scanned and the most recent completed epoch is selected. There is also training_log.jsonl, which contains loss information and is also saved to the output directory.

## Evaluation

To get performance metrics for a checkpoint, use the following
```bash
python evaluate_waymo_model.py \
   --checkpoint checkpoints/pointpillars_waymo_40x30.pth \
   --split validation \
   --config config/pillars.yaml \
   --output_path metrics/results.json
   --n_frames 1000
```
The command line arguments:
* checkpoint: the path to the saved .pth checkpoint.
* split: the dataset split to evaluate (training, validation, test)
* config: the path to the config file, defaults to config/pillars.yaml
* output_path: the path for saving results, defaults to metrics/results.json
* n_frames: optional limit on frames used for evaluation, if unspecified the entire split will be used.

The metrics included in evaluation are:
* Per class Average Precision (AP) at IoU thresholds of 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, and 0.9. The confidence scores required for positive detections are also varied using this range.
* Mean Average Precision (mAP) across the above IoU range.
* Precision, Recall, and F1.
* Counts for True Positives, False Positives, and False Negatives.

## References
Lang, A. H., Vora, S., Caesar, H., Zhou, L., Yang, J., & Beijbom, O. (2019). Pointpillars: Fast encoders for object detection from point clouds. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition (pp. 12697-12705).

Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection. In Proceedings of the IEEE international conference on computer vision (pp. 2980-2988).


