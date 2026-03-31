"""Pytorch Dataset and Dataloader for Waymo Open Dataset v2.

This code was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for
Non-Commercial Use, available at waymo.com/open/terms, and your access and use of such work are governed by the terms
and conditions therein.

This module is a PyTorch dataset class that loads lidar point clouds (both returns), camera images, bounding boxes, and
calibration data. It also provides a suite of augmentation options, filtering of data by the user-set region of
interest, and a collate function for batching data. Note that this doesn't use the Waymo api, the data must be converted
to pickle files using a separate script (https://github.com/m-mcninch/waymo-open-dataset-v2-converter).
"""
import io
import pickle
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import transforms


class WaymoDataset(Dataset):
    """PyTorch Dataset class for Waymo Open Dataset v2.

    This loads Waymo data that has been converted to pickle files organized by context, frame, and then sensor. It
    supports lidar point clouds, camera images, bounding boxes, and calibration data. The class can also augment data
    and filter by region-of-interest (ROI).

    Args:
        dataset_dir: str of Path, the root directory with pickle files.
        split: str, the dataset split directory in root such as "training" or "validation".
        datatypes: set(str), the datatypes to load. The options are "lidar", "lidar_box", "lidar_calibration",
            "camera_image", "camera_box", "camera_segmentation", "camera_calibration", and "vehicle_pose".
        training: bool, set to False for validation or testing to skip augmentation.
        lidar_augmentation_dict: dictionary with augmentation options. If set to None augmentation will be skipped.
            samples_per_epoch: int, the number of samples per epoch. If set to None all data will be used. The
            keys/values are:
            apply_y_flip: bool, enable/disable flip.
            y_flip_prob: float, probability of y_flip being applied 0-1.0.
            apply_rotation: bool, enable/disable rotation.
            rotation_prob: float, probability of rotation being applied 0-1.0.
            min_rotation_angle: float, the minimum possible rotation in radians.
            max_rotation_angle: float, the maximum possible rotation in radians.
            apply_scaling: bool, enable/disable scaling.
            scaling_prob: float, probability of scaling being applied 0-1.0.
            min_scale: float, minimum scale factor >0-1.0.
            max_scale: float, maximum scale factor >=min_scale-1.0.
            apply_translation: bool, enable/disable translation.
            translation_prob: bool, probability of translation being applied.
            min_translation_x: float, minimum translation about x-axis (+forward for Waymo) in meters.
            max_translation_x: float, maximum translation about x-axis in meters.
            min_translation_y: float, minimum translation about y-axis (+left for Waymo) in meters.
            max_translation_y: float, maximum translation about y-axis in meters.
            apply_noise: bool, enable/disable adding noise to data.
            noise_prob: float, probability of applying noise augmentations.
            point_deviation: float, standard deviation for Gaussian noise applied to the points coordinates.
            intensity_deviation: float, standard deviation for Gaussian noise applied to lidar intensity values.
            elongation_deviation: float, standard deviation for Gaussian noise applied to lidar elongation values.
            apply_shuffle: bool, enable/disable random reordering of point cloud.
            shuffle_prob: float, probability of shuffling points 0-1.0.
        laser_ids: list(int), the lidar sensors that will be loaded. The default value [1] is for the top medium-range.
            lidar (about 75m). IDs 2-5 are shorter range lidar (20m) on the front, left, right, and rear of the vehicle.
            This selection is only applied if a lidar option is included in datatypes.
        camera_ids: list(int), the camera images to load. Default is [1,2,3] and IDs refer to 1) front 2) front-left 3)
            front-right 4) side-left and 5) side-right. The selection is only applied if a camera option is included in
            datatypes.
        include_lidar_second_return: bool, optional second return from lidar. Defaults to True.
        roi: dictionary, the region of interest. The lidar points and 3D bounding boxes outside of the roi are removed
            after augmentation.  The keys are "x_min", "x_max", "y_min", "y_max", "z_min", and "z_max". If set to None
            all points and boxes are retained. Specific limits on each axis can also be set to None removing that
            filtering, so it is possible to limit only x_min or x_max, for example, while allowing all point about z.
            Defaults to None.

    Attributes:
        frames: list(tuple), a list of all frames across contexts (scenes). Each tuple has (context_name,
            frame_id)
        waymo_class_remaps: dictionary, this is used to convert the original Waymo class ids to the model's class ids.
            The key is the Waymo class_id and the value is the new target. The map is Vehicle from class_id 1 to 2,
            Pedestrian from 2 to 0, and Cyclist from 4 to 1.
        contexts: list(str), all contexts in the dataset split.
        lidar_calibrations: dictionary, lidar calibration data for each context. Calibration data is preloaded.
        camera_calibrations: dictionary, camera calibration data for each context.
        metadata: dictionary, the metadata for each context.
    """

    def __init__(self,
                 dataset_dir,
                 split,
                 datatypes=set(["lidar", "lidar_box"]),
                 training=False,
                 lidar_augmentation_dict=None,
                 samples_per_epoch=None,
                 laser_ids=[1],
                 camera_ids=[1, 2, 3],
                 include_lidar_second_return=True,
                 roi=None
                 ):
        self.data_dir = dataset_dir
        self.split = split
        self.frame_datatypes = []
        self.calibration_types = []
        self.training = training
        self.samples_per_epoch = samples_per_epoch
        self.laser_ids = laser_ids
        self.camera_ids = camera_ids
        self.include_lidar_second_return = include_lidar_second_return
        self.frames = []
        self.epochs = []
        self.lidar_calibrations = {}
        self.camera_calibrations = {}
        self.metadata = {}
        # This remap classes ids: Vehicle, pedestrian, cyclist, and original class 3 (sign) is dropped.
        # The remap should be changed to an input dictionary. This can be the default. The documentation
        # should include all classes_ids.
        self.waymo_class_remaps = {
            1: 2,
            2: 0,
            4: 1
        }
        self.contexts = self.read_contexts(dataset_dir, split)
        self.roi = self.set_roi(roi)
        self.lidar_augmentation = lidar_augmentation_dict
        self.initialize_dataset(datatypes)

    def read_contexts(self, dataset_dir, split):
        """Creates list all contexts in the dataset split directory

        This method scan the split directory and finds all context names. Each context is a scene roughly 20 seconds in
        length consisting of about 200 frames.

        Args:
            dataset_dir: str or Path, the dataset's root directory.
            split: str, the dataset's split in use. "training" for example.

        Returns:
            list(str): list of context names/directories found in the split.

        """
        contexts = []
        dataset_dir = Path(dataset_dir)
        split_dir = dataset_dir / split
        for context_dir in split_dir.iterdir():
            if context_dir.is_dir():
                contexts.append(context_dir.name)
        return contexts

    def set_roi(self, roi):
        """Validate region of interest bounds and print for user

        A brief method to check that the bounds on region of interest are compatible and casts to float. The values are
        printed to console. The Waymo convention is +x forward, +y left, and +z up. The maximum lidar range is ~75
        meters.

        Args:
            roi: dictionary or None. The dictionary keys expected are "x_min","x_max","y_min","y_max","z_min, and
                "z_max". Values can numeric or None (no limit). If the roi is set to None no data will be filtered. Any
                keys in the input dictionary not in the dims list will be ignored.

        Return:
             dictionary or None: the dictionary will have the six keys lists in dims with corresponding float values or
                None.
        """
        if roi is None:
            print("ROI undefined: no filtering in range data.")
            return None
        else:
            dims = ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]
            processed_roi = {}
            for dim in dims:
                if dim in roi:
                    try:
                        if roi[dim] is None:
                            processed_roi[dim] = None
                        else:
                            processed_roi[dim] = float(roi[dim])
                    except Exception as e:
                        print(f"{e}. Unable to set {dim} to {roi[dim]}. Defaulting to no limit.")
                else:
                    print(f"Missing value for {dim}. Defaulting to no limit.")
                    processed_roi[dim] = None
            print(f"ROI: x_min={processed_roi['x_min']}, x_max={processed_roi['x_max']},"
                  f"y_min={processed_roi['y_min']}, y_max={processed_roi['y_max']},"
                  f" z_min = {processed_roi['z_min']}, z_max={processed_roi['z_max']}")
            return processed_roi

    def initialize_dataset(self, datatypes):
        """ Initializes the dataset by preloading metadata and calibrations, as well as building the frame list.

        This method calls load_metadata and load_calibration to load metadata and requested calibrations that are unique
        to each context. build_frame_dict is called, which is a method used to build an index of all frames across
        contexts.

        Args:
            datatypes: set(str), the datatypes to load. The options are "lidar", "lidar_box", "lidar_calibration",
                "camera_image", "camera_box", "camera_segmentation", "camera_calibration", and "vehicle_pose".
        """
        print("Initializing dataset...")
        for data in datatypes:
            if data in ["lidar_calibration", "camera_calibration"]:
                self.calibration_types.append(data)
            else:
                self.frame_datatypes.append(data)
        for context in self.contexts:
            context_dir = self.data_dir / self.split / context
            self.load_metadata(context, context_dir)
            if len(self.calibration_types) > 0:
                self.load_calibrations(context, context_dir)
            if len(self.frame_datatypes) > 0:
                self.build_frame_dict(context, context_dir)

    def load_metadata(self, context, context_dir):
        metadata_dir = context_dir / "metadata.pkl"
        if metadata_dir.exists():
            try:
                with open(metadata_dir, "rb") as f:
                    self.metadata[context] = pickle.load(f)
            except Exception as e:
                print(f"Missing metadata for context {context}.")

    # Calibration are per context, so if requested these are preloaded for the entire dataset. Lidar
    # data and bounding boxes are already in the vehicle frame.
    def load_calibrations(self, context, context_dir):
        for calibration_type in self.calibration_types:
            if calibration_type == "lidar_calibration":
                lidar_cal_dir = context_dir / "lidar_calibration" / "calibration.pkl"
                if lidar_cal_dir.exists():
                    try:
                        with open(lidar_cal_dir, "rb") as f:
                            self.lidar_calibrations[context] = pickle.load(f)
                    except Exception as e:
                        print(f"{e}. Unable to load {lidar_cal_dir} for context {context}")
                else:
                    print(f"Unable to locate lidar calibration at {lidar_cal_dir} for context {context}.")
            elif calibration_type == "camera_calibration":
                cam_cal_dir = context_dir / "camera_calibration" / "calibration.pkl"
                if cam_cal_dir.exists():
                    try:
                        with open(cam_cal_dir, "rb") as f:
                            self.camera_calibrations[context] = pickle.load(f)
                    except Exception as e:
                        print(f"{e}. Unable to load {cam_cal_dir} for context {context}.")
                else:
                    print(f"Unable to locate camera calibration at {cam_cal_dir} for context {context}.")

    def build_frame_dict(self, context, context_dir):
        context_frames = set()
        for datatype in self.frame_datatypes:
            datatype_frames = []
            if datatype == "lidar":
                lidar_dir = context_dir / "lidar"
                if lidar_dir.exists():
                    for laser_id in self.laser_ids:
                        for r in ["return1", "return2"]:
                            laser_return_dir = lidar_dir / str(laser_id) / r
                            if laser_return_dir.exists():
                                for pkl in laser_return_dir.glob("*.pkl"):
                                    try:
                                        datatype_frames.append(int(pkl.stem))
                                    except Exception as e:
                                        print(f"{e}. Unable to parse {r} for laser {laser_id} in context {context}.")
                else:
                    print(f"Unable to locate lidar directory at {lidar_dir}")

            elif datatype in ["vehicle_pose", "lidar_box", "lidar_pose"]:
                dir = context_dir / datatype
                if dir.exists():
                    for pkl in dir.glob("*.pkl"):
                        try:
                            datatype_frames.append(int(pkl.stem))
                        except Exception as e:
                            print(f"{e}. Unable to parse file for {datatype}.")
                else:
                    print(f"Unable to locate directory for {datatype} at {dir} in context {context}.")

            elif datatype in ["camera_image", "camera_box", "camera_segmentation"]:
                cam_dir = context_dir / datatype
                if cam_dir.exists():
                    for cam_id in self.camera_ids:
                        cam_id_dir = cam_dir / str(cam_id)
                        for pkl in cam_id_dir.glob("*.pkl"):
                            try:
                                datatype_frames.append(int(pkl.stem))
                            except Exception as e:
                                print(f"{e}. Unable to read file for camera {cam_id} in context {context}.")
            context_frames.update(datatype_frames)

        for frame_id in sorted(context_frames):
            self.frames.append((context, frame_id))

    def __len__(self):
        if self.samples_per_epoch is not None:
            return min(len(self.frames), self.samples_per_epoch)
        else:
            return len(self.frames)

    def __getitem__(self, idx):
        frame_context, frame_id = self.frames[idx]
        frame_data = self.load_frame(frame_context, frame_id)
        return frame_data

    def load_frame(self, frame_context, frame_id):
        """ Load user-requested data for a single frame.

        This is the primary method to load data for PyTorch's __getitem__ function. The context and frame are used to
        load the request pickle files. The data is assigned to a dictionary, optional augmentation is applied, and the
        results are filtered to keep the region of interest.

        Args:
            frame_context: str, the context name.
            frame_id: int, the frame id specific to that context. The frame numbering for each context starts from 000
                and runs to ~200.

        Returns:
            dictionary: the requested data. The keys include:
                camera_ids: list(int), the selected cameras to be used when loading camera datatypes. The IDs refer to
                    cameras: 1) front 2) front-left 3) front-right 4) side-left and 5) side-right.
                lidar_calibration: dictionary, lidar calibration data for the frame's context. The keys are:
                    laser_name: int, the laser id.
                    context: str, the dataset context for the calibration data.
                    extrinsic_transform: nested list of shape (4,4). The homogeneous matrix to transform points from the
                     lidar to vehicle frame.
                    beam_inclinations: dictionary, keys are "min", "max", and "values". All are floats, "values" is the
                        list of beam angles in radians, while "min" and "max" are the min/max angles.
                camera_calibration: dictionary, camera calibration data for the frame's context. The keys are:
                    camera_name: int, the camera_id
                    context: str, the dataset context for the calibration data.
                    intrinsic: dictionary, the intrinsic calibration data. The data are float values for keys f_u, f_v,
                        c_u, c_v, k1, k2, k3, p1, and p2. f refers to the focal length, c is the principal point, and k
                        and p are distortion coefficients.
                    extrinsic: nested list of shape (4,4). The homogeneous matrix to transform points from the camera to
                        vehicle frame.
                    width: int, the image width.
                    height: int, the image height.
                vehicle_pose: shape of (4,4). The transformation matrix to switch from vehicle to world frame.
                points: torch.Tensor, shape of (n_points, 5). Each point contains [x, y, z, intensity, elongation] and
                    coordinates are in the vehicle frame. Units are meters for coordinates and radians for heading.
                bboxes_3d: torch.Tensor, shape of (n_boxes, 8). Each box tensor consists of [center_x, center_y,
                    center_z, size_x, size_y, size_z, heading(yaw), class].
                labels_3d: torch.Tensor, shape of (n_boxes,). The class ids (long) for 3d bounding boxes.
                images: dictionary, each key is a camera_id and the value is a torch.Tensor of shape (3, height,
                    width) containing the image data.
                bboxes: dictionary, each key is a camera_id and the value is a torch.Tensor of shape (n, 5) where n
                    is the number of boxes and each box is [center x, center y, size x, size y, class_id].
                labels: torch.Tensor, shape is (n,). Class ids for 2d bounding boxes.
                camera_segmentation: dictionary, each key is a camera_id and the value is a nested dictionary containing
                    the specific camera's segmentation data. The keys for each camera's segmentation are:
                    panoptic_label: torch.Tensor, the image data. Each pixel is a combined id containing the class and
                        instance ids.
                    panoptic_label_divisor: int, the divisor applied to panoptic label. Derives class and instance ids
                        using // and % operations.
                    instance_mapping: dictionary, used to map local object instances to global tracking. The keys are:
                        local_instance_ids: np.array, integers of shape (n) for instance ids
                        global_instance_ids: np.array, integers of shape (n) for global ids.
                        is_tracked: np.array, booleans in which True indicates the instance is tracked over time.
        """
        # There is some inconsistency in the datatypes. Evaluate with more use whether to cast data like the transforms
        # to np.array or torch.Tensor. It may also be better to not cast certain data like images to tensor and leave
        # as a pil or byte array.
        frame_id = f"{frame_id:03d}"
        frame_data = {}
        frame_data["camera_ids"] = self.camera_ids
        context_dir = self.data_dir / self.split / frame_context

        if "lidar_calibration" in self.calibration_types:
            frame_data["lidar_calibration"] = self.lidar_calibrations[frame_context]

        if "camera_calibration" in self.calibration_types:
            frame_data["camera_calibration"] = self.camera_calibrations[frame_context]

        if "vehicle_pose" in self.frame_datatypes:
            vehicle_pose_path = context_dir / "vehicle_pose" / f"{frame_id}.pkl"
            with open(vehicle_pose_path, "rb") as f:
                vehicle_pose_dict = pickle.load(f)
            frame_data["vehicle_pose"] = vehicle_pose_dict["world_from_vehicle"]

        if "lidar" in self.frame_datatypes:
            lidar_dir = context_dir / "lidar"
            points = []
            for laser_id in self.laser_ids:
                laser_dir = lidar_dir / str(laser_id)
                return_one_path = laser_dir / "return1" / f"{frame_id}.pkl"
                with open(return_one_path, "rb") as f:
                    return_one_data = pickle.load(f)
                    points.append(torch.from_numpy(return_one_data["points"]).float())
                if self.include_lidar_second_return:
                    return_two_path = laser_dir / "return2" / f"{frame_id}.pkl"
                    with open(return_two_path, "rb") as f:
                        return_two_data = pickle.load(f)
                        points.append(torch.from_numpy(return_two_data["points"]).float())
            frame_data["points"] = torch.cat(points, dim=0)

        if "lidar_box" in self.frame_datatypes:
            lidar_box_path = context_dir / "lidar_box" / f"{frame_id}.pkl"
            if lidar_box_path.exists():
                with open(lidar_box_path, "rb") as f:
                    lidar_box_dict = pickle.load(f)
                gt_boxes = lidar_box_dict["gt_boxes"]
                if len(gt_boxes) > 0:
                    lidar_boxes = []
                    for box in gt_boxes:
                        waymo_class = box["type"]
                        if waymo_class in self.waymo_class_remaps:
                            class_id = self.waymo_class_remaps[waymo_class]
                            box_tensor = torch.tensor([
                                box["center"]["x"],
                                box["center"]["y"],
                                box["center"]["z"],
                                box["size"]["x"],
                                box["size"]["y"],
                                box["size"]["z"],
                                box["heading"],
                                class_id
                            ], dtype=torch.float32)
                            lidar_boxes.append(box_tensor)
                    if len(lidar_boxes) > 0:
                        lidar_boxes = torch.stack(lidar_boxes)
                        frame_data["bboxes_3d"] = lidar_boxes[:, :7]
                        frame_data["labels_3d"] = lidar_boxes[:, 7].long()

                    else:
                        frame_data["bboxes_3d"] = torch.zeros((0, 7), dtype=torch.float32)
                        frame_data["labels_3d"] = torch.zeros((0,), dtype=torch.long)
                else:
                    frame_data["bboxes_3d"] = torch.zeros((0, 7), dtype=torch.float32)
                    frame_data["labels_3d"] = torch.zeros((0,), dtype=torch.long)

        if "camera_image" in self.frame_datatypes:
            camera_dir = context_dir / "camera_image"
            camera_images = {}
            pil_tensor_transform = transforms.ToTensor()
            for camera_id in self.camera_ids:
                camera_id_dir = camera_dir / str(camera_id)
                image_path = camera_id_dir / f"{frame_id}.pkl"
                if image_path.exists():
                    with open(image_path, "rb") as f:
                        image_dict = pickle.load(f)
                    byte_image = image_dict["image"]
                    pil_image = Image.open(io.BytesIO(byte_image))
                    camera_images[camera_id] = pil_tensor_transform(pil_image)
            frame_data["images"] = camera_images

        if "camera_box" in self.frame_datatypes:
            camera_boxes = {}
            camera_labels = {}
            camera_box_dir = context_dir / "camera_box"
            for camera_id in self.camera_ids:
                camera_id_dir = camera_box_dir / str(camera_id)
                box_path = camera_id_dir / f"{frame_id}.pkl"
                if box_path.exists():
                    with open(box_path, "rb") as f:
                        camera_box_dict = pickle.load(f)
                    boxes = camera_box_dict["boxes"]
                    camera_boxes_list = []
                    for box in boxes:
                        waymo_class = box["type"]
                        if waymo_class in self.waymo_class_remaps:
                            class_id = self.waymo_class_remaps[waymo_class]
                            camera_boxes_list.append(
                                torch.tensor([
                                    box["center"]["x"],
                                    box["center"]["y"],
                                    box["size"]["x"],
                                    box["size"]["y"],
                                    class_id
                                ], dtype=torch.float32)
                            )
                    if len(camera_boxes_list) > 0:
                        camera_boxes_torch = torch.stack(camera_boxes_list)
                        camera_boxes[camera_id] = camera_boxes_torch[:, :4]
                        camera_labels[camera_id] = camera_boxes_torch[:, 4].long()
                    else:
                        camera_boxes[camera_id] = torch.zeros((0, 4), dtype=torch.float32)
                        camera_labels[camera_id] = torch.zeros((0,), dtype=torch.long)
            frame_data["bboxes"] = camera_boxes
            frame_data["labels"] = camera_labels

        if "camera_segmentation" in self.frame_datatypes:
            camera_segmentation = {}
            camera_segmentation_dir = context_dir / "camera_segmentation"
            for camera_id in self.camera_ids:
                camera_segmentation_path = camera_segmentation_dir / str(camera_id) / f"{frame_id}.pkl"
                if camera_segmentation_path.exists():
                    with open(camera_segmentation_path, "rb") as f:
                        camera_segmentation_dict = pickle.load(f)
                    byte_image = camera_segmentation_dict["panoptic_label"]
                    pil_image = Image.open(io.BytesIO(byte_image))
                    panoptic_label = torch.from_numpy(np.array(pil_image))
                    camera_segmentation[camera_id] = {
                        "panoptic_label": panoptic_label,
                        "panoptic_label_divisor": camera_segmentation_dict["panoptic_label_divisor"],
                        "instance_mapping": camera_segmentation_dict["instance_mapping"]
                    }
            frame_data["camera_segmentation"] = camera_segmentation

        if self.lidar_augmentation is not None and len(frame_data["points"]) > 0:
            frame_data = self.apply_lidar_augmentation(frame_data)

        if self.roi is not None:
            frame_data = self.filter_roi(frame_data)
        return frame_data

    def apply_lidar_augmentation(self, frame_data):
        """Augment lidar point cloud data and bounding boxes.

        Each augmentation is applied independently with user assigned probabilities. For geometric augmentations like
        y-flip or rotation, the augmentation is also applied to the bounding boxes. Augmentations are applied in the
        following order: y-flip, rotation, scaling, translation, noise, and point shuffling.

        Args:
            frame_data: dictionary, the frame data containing "lidar" and lidar_box" keys.

        Returns:
             dictionary: the frame_data with the same structure post augmentation.
        """
        # This flips points and boxes about the y-axis. The convention for Waymo is +y left, so this is mirroring left-
        # right.
        if self.lidar_augmentation["apply_y_flip"]:
            if random.random() <= self.lidar_augmentation["y_flip_prob"]:
                frame_data["points"][:, 1] = -frame_data["points"][:, 1]
                if len(frame_data["bboxes_3d"]) > 0:
                    frame_data["bboxes_3d"][:, 1] = -frame_data["bboxes_3d"][:, 1]
                    frame_data["bboxes_3d"][:, 6] = -frame_data["bboxes_3d"][:, 6]
                    # Convert heading to -pi,pi after flip
                    frame_data["bboxes_3d"][:, 6] = torch.atan2(torch.sin(frame_data["bboxes_3d"][:, 6]),
                                                                torch.cos(frame_data["bboxes_3d"][:, 6]))

        # This augmentation rotates a random angle between the user set min/max values. Angles are in radians.
        if self.lidar_augmentation["apply_rotation"]:
            if random.random() <= self.lidar_augmentation["rotation_prob"]:
                angle = torch.tensor(random.uniform(self.lidar_augmentation["min_rotation_angle"],
                                                    self.lidar_augmentation["max_rotation_angle"]))
                cos_val = torch.cos(angle)
                sin_val = torch.sin(angle)
                points_x = frame_data["points"][:, 0] * cos_val - frame_data["points"][:, 1] * sin_val
                points_y = frame_data["points"][:, 0] * sin_val + frame_data["points"][:, 1] * cos_val
                frame_data["points"][:, 0] = points_x
                frame_data["points"][:, 1] = points_y
                if len(frame_data["bboxes_3d"]) > 0:
                    box_points_x = frame_data["bboxes_3d"][:, 0] * cos_val - frame_data["bboxes_3d"][:, 1] * sin_val
                    box_points_y = frame_data["bboxes_3d"][:, 0] * sin_val + frame_data["bboxes_3d"][:, 1] * cos_val
                    frame_data["bboxes_3d"][:, 0] = box_points_x
                    frame_data["bboxes_3d"][:, 1] = box_points_y
                    frame_data["bboxes_3d"][:, 6] += angle
                    frame_data["bboxes_3d"][:, 6] = torch.atan2(torch.sin(frame_data["bboxes_3d"][:, 6]),
                                                                torch.cos(frame_data["bboxes_3d"][:, 6]))

        # This scales point coordinates and box sizes by a random value sampled between min_scale and max_scale.
        if self.lidar_augmentation["apply_scaling"]:
            if random.random() <= self.lidar_augmentation["scaling_prob"]:
                scale_factor = random.uniform(self.lidar_augmentation["min_scale"],
                                              self.lidar_augmentation["max_scale"])
                frame_data["points"][:, 0:3] *= scale_factor
                if len(frame_data["bboxes_3d"]) > 0:
                    frame_data["bboxes_3d"][:, 0:6] *= scale_factor

        # This translates points and boxes about x and y a random value between user-specified min/max. There are
        # separate limits for each axis.
        if self.lidar_augmentation["apply_translation"]:
            if random.random() <= self.lidar_augmentation["translation_prob"]:
                translation_x = random.uniform(self.lidar_augmentation["min_translation_x"],
                                               self.lidar_augmentation["max_translation_x"])
                translation_y = random.uniform(self.lidar_augmentation["min_translation_y"],
                                               self.lidar_augmentation["max_translation_y"])
                frame_data["points"][:, 0] += translation_x
                frame_data["points"][:, 1] += translation_y
                if len(frame_data["bboxes_3d"]) > 0:
                    frame_data["bboxes_3d"][:, 0] += translation_x
                    frame_data["bboxes_3d"][:, 1] += translation_y

        # Gaussian noise is added to the point cloud position, intensity, and elongation. The parameters for each are
        # standard deviations for the respective noise.
        if self.lidar_augmentation["apply_noise"]:
            if random.random() <= self.lidar_augmentation["noise_prob"]:
                xyz_noise = torch.randn_like(frame_data["points"][:, 0:3]) * self.lidar_augmentation["point_deviation"]
                frame_data["points"][:, 0:3] += xyz_noise
                intensity_noise = torch.randn_like(frame_data["points"][:, 3]) * self.lidar_augmentation[
                    "intensity_deviation"]
                frame_data["points"][:, 3] += intensity_noise
                elongation_noise = torch.randn_like(frame_data["points"][:, 4]) * self.lidar_augmentation[
                    "elongation_deviation"]
                frame_data["points"][:, 4] += elongation_noise

        # Random reordering of points with no change in data.
        if self.lidar_augmentation["apply_shuffle"] is True:
            if random.random() <= self.lidar_augmentation["shuffle_prob"]:
                frame_data["points"] = frame_data["points"][torch.randperm(len(frame_data["points"]))]

        return frame_data

    def filter_roi(self, frame_data):
        """Remove lidar point cloud and box data outside the region of interest.

        This method calls filter_points and filter_lidar_box to remove point cloud data and bounding boxes
        outside the roi.

        Args:
            frame_data: dictionary, the data for a frame. The expected keys are "points", "bboxes_3d", and labels_3d.

        Return:
             frame_data: dictionary, same structure as input frame_data post filtering.

        """
        if "points" in frame_data:
            frame_data["points"] = self.filter_points(frame_data["points"])
        if "bboxes_3d" in frame_data and "labels_3d" in frame_data:
            frame_data["bboxes_3d"], frame_data["labels_3d"] = self.filter_lidar_box(frame_data["bboxes_3d"],
                                                                                     frame_data["labels_3d"])
        return frame_data

    def filter_points(self, points):
        """Remove points outside of region of interest range.

        This is a short method that builds a range mask for min/max about each axis and then uses this mask to filter
        points. Any min/max parameter set to None will allow any data.

        Args:
            points: torch.Tensor, shape is (n, 5). Each point is [x, y, z, intensity, elongation].

        Returns:
            torch.Tensor: shape is (m, 5). The structure is the same as input points, but with the number of
                points reduced as needed by filtering.
        """
        range_mask = torch.ones(len(points), dtype=torch.bool)
        if self.roi is not None:
            if self.roi["x_min"] is not None:
                range_mask = range_mask & (points[:, 0] >= self.roi["x_min"])
            if self.roi["x_max"] is not None:
                range_mask = range_mask & (points[:, 0] <= self.roi["x_max"])
            if self.roi["y_min"] is not None:
                range_mask = range_mask & (points[:, 1] >= self.roi["y_min"])
            if self.roi["y_max"] is not None:
                range_mask = range_mask & (points[:, 1] <= self.roi["y_max"])
            if self.roi["z_min"] is not None:
                range_mask = range_mask & (points[:, 2] >= self.roi["z_min"])
            if self.roi["z_max"] is not None:
                range_mask = range_mask & (points[:, 2] <= self.roi["z_max"])
            return points[range_mask]
        else:
            return points

    def filter_lidar_box(self, bboxes_3d, labels_3d):
        """Remove 3D bounding boxes outside the region of interest.

        This method filters boxes outside of the roi by building a min/max range mask covering each axis. Any min/max
        set to None will allow any data. This uses the center coordinate of the bounding box to determine whether the
        box is in the roi.

        Args:
            bboxes_3d: torch.Tensor, shape of (n, 7). Each box is [center x, center y, center z, size x, size y, size z,
                heading)
            labels_3d: torch.long, shape of (n,). Each label is a class id for a corresponding bounding box.

        Returns:
             torch.Tensor: shape of (m, 7). Same structure as input lidar_box, but with the number of boxes reduced as
                needed.
             torch.Tensor: shape of (m,). Same structure as input, with the number of labels reduced to match the
                 filtered bounding boxes.
        """
        range_mask = torch.ones(len(bboxes_3d), dtype=torch.bool)
        if self.roi is not None:
            if self.roi["x_min"] is not None:
                range_mask = range_mask & (bboxes_3d[:, 0] >= self.roi["x_min"])
            if self.roi["x_max"] is not None:
                range_mask = range_mask & (bboxes_3d[:, 0] <= self.roi["x_max"])
            if self.roi["y_min"] is not None:
                range_mask = range_mask & (bboxes_3d[:, 1] >= self.roi["y_min"])
            if self.roi["y_max"] is not None:
                range_mask = range_mask & (bboxes_3d[:, 1] <= self.roi["y_max"])
            if self.roi["z_min"] is not None:
                range_mask = range_mask & (bboxes_3d[:, 2] >= self.roi["z_min"])
            if self.roi["z_max"] is not None:
                range_mask = range_mask & (bboxes_3d[:, 2] <= self.roi["z_max"])
            return bboxes_3d[range_mask], labels_3d[range_mask]
        else:
            return bboxes_3d, labels_3d


def collate_waymo(batch, datatypes):
    """Collate function to batch frames for Waymo Open Dataset v2.

    Some input data for Waymo is of variable length, such as the point clouds and lidar boxes that don't have a fixed
    length. This is a custom solution to collate variable-length data across the batch. For variable length datatypes,
    a batch id is added and then all frames for that datatype are concatenated to a single tensor. For fixed sizes like
    camera_image, the image tensor can be stacked along a batch dimension and then keyed to the camera_id. For any
    datatypes missing for a frame, they should be left empty if a list and zero-sized with the correct shape if a
    tensor.

    Args:
        batch: list(dict), each dictionary is the data for a single frame retrieved using __getitem__. The keys will
            vary depending upon the datatypes requested. See load_frame, which is called by __getitem__ for more detail.
        datatypes: set(str), the datatypes included in the batch data. The options are "lidar", "lidar_box",
            "lidar_calibration", "camera_image", "camera_box", "camera_segmentation", "camera_calibration", and
            "vehicle_pose".

    Returns:
        dictionary: the batched data. The keys are:
            batch_size: int, the number of frames in the batch.
            points: torch.Tensor, batched points of shape (n, 6) in which each point is [batch_idx, x, y, z, intensity,
                elongation].
            bboxes_3d: torch.Tensor, batched bounding boxes of shape (n, 8). Each box os described by [batch_idx, center
                x, center y, center z, size x, size y, size z, heading].
            labels_3d: torch.Tensor, batched class labels of shape (n,).
            images: dictionary, each key is a camera_id (int) and the values for the corresponding tensor are
                [batch_size, 3, height, width].
            bboxes: dictionary, each key is a camera_id and the value is a tensor of shape (n, 5) where n is the
                number of boxes. Each box is described by [batch_idx, center x, center y, size x, size y].
            labels: dictionary, the class labels corresponding to bboxes. Again, camera_id is the key and the value is
                the labels as torch.Tensor.
            camera_segmentation: dictionary, each key is a camera_id and the value is a nested dictionary of format:
                panoptic_labels: shape if (batch_size, height, width).
                panoptic_label_divisor: int, taken from first frame.
                instance_mapping: list, each frame's mapping dictionary. See load_frame for more detail.
            vehicle_pose: list, transform matrices of shape (4,4) for each frame. For pose and calibration details see
                load_frame.
            lidar_calibration: list, lidar calibration dictionary for each frame.
            camera_calibration: list, camera calibration for each frame.
    """
    if len(batch) == 0:
        batch_data = {"batch_size": 0}
        for type in datatypes:
            if type == "lidar":
                batch_data["points"] = torch.zeros((0, 6), dtype=torch.float32)
            elif type == "lidar_box":
                batch_data["bboxes_3d"] = torch.zeros((0, 8), dtype=torch.float32)
                batch_data["labels_3d"] = torch.zeros((0,), dtype=torch.long)
            elif type == "vehicle_pose":
                batch_data["vehicle_pose"] = []
            elif type == "lidar_pose":
                batch_data["lidar_pose"] = []
            elif type == "camera_image":
                batch_data["images"] = {}
            elif type == "camera_box":
                batch_data["bboxes"] = {}
                batch_data["labels"] = {}
        return batch_data

    batch_data = {"batch_size": len(batch)}
    if "lidar" in datatypes:
        batch_points = []
        for batch_idx, frame_data in enumerate(batch):
            points = frame_data.get("points")
            if points is not None:
                batch_inds = torch.full((len(points), 1), batch_idx, dtype=points.dtype)
                batch_points.append(torch.cat([batch_inds, points], dim=1))
        if batch_points:
            batch_data["points"] = torch.cat(batch_points, dim=0)
        else:
            batch_data["points"] = torch.zeros((0, 6), dtype=torch.float32)

    if "lidar_box" in datatypes:
        batch_bboxes_3d = []
        batch_labels_3d = []
        for batch_idx, frame_data in enumerate(batch):
            bboxes_3d = frame_data.get("bboxes_3d")
            labels_3d = frame_data.get("labels_3d")
            if bboxes_3d is not None and len(bboxes_3d) > 0:
                batch_inds = torch.full((len(bboxes_3d), 1), batch_idx, dtype=bboxes_3d.dtype)
                batch_bboxes_3d.append(torch.cat([batch_inds, bboxes_3d], dim=1))
                batch_labels_3d.append(labels_3d)
        if batch_labels_3d:
            batch_data["bboxes_3d"] = torch.cat(batch_bboxes_3d, dim=0)
            batch_data["labels_3d"] = torch.cat(batch_labels_3d, dim=0)
        else:
            batch_data["bboxes_3d"] = torch.zeros((0, 8), dtype=torch.float32)
            batch_data["labels_3d"] = torch.zeros((0,), dtype=torch.long)

    if "vehicle_pose" in datatypes:
        batch_vehicle_pose = []
        for frame_data in batch:
            if "vehicle_pose" in frame_data:
                batch_vehicle_pose.append(frame_data["vehicle_pose"])
            else:
                batch_vehicle_pose.append(None)
        if batch_vehicle_pose:
            batch_data["vehicle_pose"] = batch_vehicle_pose

    if "lidar_pose" in datatypes:
        batch_lidar_pose = []
        for frame_data in batch:
            if "lidar_pose" in frame_data:
                batch_lidar_pose.append(frame_data["lidar_pose"])
            else:
                batch_lidar_pose.append(None)
        if batch_lidar_pose:
            batch_data["lidar_pose"] = batch_lidar_pose

    if "lidar_calibration" in datatypes:
        batch_lidar_calibration = []
        for frame_data in batch:
            if "lidar_calibration" in frame_data:
                batch_lidar_calibration.append(frame_data["lidar_calibration"])
            else:
                batch_lidar_calibration.append(None)
        if batch_lidar_calibration:
            batch_data["lidar_calibration"] = batch_lidar_calibration

    if "camera_calibration" in datatypes:
        batch_camera_calibration = []
        for frame_data in batch:
            if "camera_calibration" in frame_data:
                batch_camera_calibration.append(frame_data["camera_calibration"])
            else:
                batch_camera_calibration.append(None)
        if batch_camera_calibration:
            batch_data["camera_calibration"] = batch_camera_calibration

    if "camera_image" in datatypes:
        camera_ids = batch[0].get("camera_ids", [])
        batch_images = {camera_id: [] for camera_id in camera_ids}
        for batch_idx, frame_data in enumerate(batch):
            images = frame_data.get("images", {})
            for camera_id in camera_ids:
                if camera_id in images:
                    image = images[camera_id]
                    batch_images[camera_id].append(image.unsqueeze(0))
        batch_data["images"] = {}
        for camera_id, image_list in batch_images.items():
            if image_list:
                batch_data["images"][camera_id] = torch.cat(image_list, dim=0)

    if "camera_box" in datatypes:
        camera_ids = batch[0].get("camera_ids", [])
        batch_bboxes = {camera_id: [] for camera_id in camera_ids}
        batch_labels = {camera_id: [] for camera_id in camera_ids}
        for batch_idx, frame_data in enumerate(batch):
            bboxes = frame_data.get("bboxes", {})
            labels = frame_data.get("labels", {})
            for camera_id in camera_ids:
                if camera_id in bboxes and len(bboxes[camera_id]) > 0:
                    boxes = bboxes[camera_id]
                    labels_camera = labels[camera_id]
                    batch_inds = torch.full((len(boxes), 1), batch_idx, dtype=boxes.dtype)
                    batch_bboxes[camera_id].append(torch.cat([batch_inds, boxes], dim=1))
                    batch_labels[camera_id].append(labels_camera)
        batch_data["bboxes"] = {}
        batch_data["labels"] = {}
        for camera_id in camera_ids:
            if batch_bboxes[camera_id]:
                batch_data["bboxes"][camera_id] = torch.cat(batch_bboxes[camera_id], dim=0)
                batch_data["labels"][camera_id] = torch.cat(batch_labels[camera_id], dim=0)
            else:
                batch_data["bboxes"][camera_id] = torch.zeros((0, 5), dtype=torch.float32)
                batch_data["labels"][camera_id] = torch.zeros((0,), dtype=torch.long)

    if "camera_segmentation" in datatypes:
        camera_ids = batch[0].get("camera_ids")
        batch_camera_segmentation = {camera_id: [] for camera_id in camera_ids}
        for batch_idx, frame_data in enumerate(batch):
            camera_segmentations = frame_data.get("camera_segmentation", {})
            for camera_id in camera_ids:
                if camera_id in camera_segmentations:
                    segmentation = camera_segmentations[camera_id]
                    batch_camera_segmentation[camera_id].append({
                        "panoptic_label": segmentation["panoptic_label"].unsqueeze(0),
                        "panoptic_label_divisor": segmentation["panoptic_label_divisor"],
                        "instance_mapping": segmentation["instance_mapping"]
                    })
        batch_data["camera_segmentation"] = {}
        for camera_id, segmentation_list in batch_camera_segmentation.items():
            if segmentation_list:
                batch_data["camera_segmentation"][camera_id] = {
                    "panoptic_labels": torch.cat([seg["panoptic_label"] for seg in segmentation_list], dim=0),
                    "panoptic_label_divisor": segmentation_list[0]["panoptic_label_divisor"],
                    "instance_mapping": [seg["instance_mapping"] for seg in segmentation_list]
                }

    return batch_data


def create_dataloader(
        dataset_dir,
        split,
        datatypes=["lidar", "lidar_box"],
        training=False,
        samples_per_epoch=None,
        lidar_augmentation_dict=None,
        laser_ids=[1],
        camera_ids=[1, 2, 3],
        include_lidar_second_return=True,
        roi={"x_min": 0.0, "x_max": 30.72, "y_min": -15.36, "y_max": 15.36, "z_min": None, "z_max": None},
        batch_size=1,
        num_workers=0,
        shuffle=False,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=0
):
    """Creates a Pytorch Dataloader instance for use with Waymo Open Dataset v2 (converted to pickle)

    This function instantiates the WaymoDataset class and creates a PyTorch DataLoader to collate batches, shuffle
    frames, etc.

    Args:
        dataset_dir: str, the path to the Waymo dataset root.
        split: str, the dataset split such as "training" or "validation".
        datatypes: list(str), the datatypes to load. The options are "lidar", "lidar_box", "lidar_calibration",
            "camera_image", "camera_box", "camera_segmentation", "camera_calibration", and "vehicle_pose".
        training: bool, whether to load data in training mode with augmentation.
        samples_per_epoch: int, max number of samples per epoch. If set to None, all data will be used. Default is None.
        lidar_augmentation_dict: dictionary, configuration options for augmentation. See WaymoDataset class for
            full description. Defaults to None.
        laser_ids: list(int), the lidar sensors that will be loaded. The default value [1] is for the top medium-range.
            lidar (about 75m). IDs 2-5 are shorter range lidar (20m) on the front, left, right, and rear of the vehicle.
        camera_ids: list(int), the camera images to load. Default is [1,2,3] and IDs refer to 1) front 2) front-left 3)
            front-right 4) side-left and 5) side-right.
        include_lidar_second_return: bool, optional second return from lidar. Defaults to True.
        roi: dictionary, the bounds for the region of interest (meters). See WaymoDataset class for full description.
            Defaults to {"x_min": 0.0, "x_max": 30.72, "y_min": -15.36, "y_max": 15.36, "z_min": None, "z_max": None}.
        batch_size: int, the number samples in each batch. Defaults to 1.
        num_workers: the number of DataLoader worker processes to run in parallel. Default is 0.e
        shuffle: bool, whether to randomly shuffle data. Default is False.
        pin_memory: bool, option to pin memory to speed up transfer to gpu. Default is False.
        persistent_workers: bool, keep workers alive across epochs. Default is False.
        prefetch_factor: int, the number of batches a worker will load ahead of request. Default is 0.

    Returns:
        torch.utils.data.DataLoader: the dataloader configured for Waymo data.
    """
    wds = WaymoDataset(
        dataset_dir,
        split,
        datatypes,
        training,
        lidar_augmentation_dict,
        samples_per_epoch,
        laser_ids,
        camera_ids,
        include_lidar_second_return,
        roi)
    collate_fn = partial(collate_waymo, datatypes=datatypes)
    dataloader = DataLoader(
        dataset=wds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor
    )
    return dataloader
