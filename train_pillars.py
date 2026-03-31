"""Script to train a PointPillars model.

Code that will train a PointPillars model for object detection. It is written for the Waymo Open Dataset v2
but could be adapted fairly easily to another dataset. Code runs the training loop with validation, supports
optional and configurable augmentation, and checkpoint save/resume. Training uses the AdamW optimizer, OneCycleLR
scheduling, mixed precision, and configurable gradient clipping.

Usage examples:
    # Start training from scratch
    python train_pillars.py --config_path path_to_config/pillars.yaml
    # Start training from most recently completed epoch
    python train_pillars.py --config_path path_to_config/pillars.yaml --resume
"""
import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from torch.amp import autocast, GradScaler
from tqdm import tqdm

from datasets.waymo_v2_dataset import create_dataloader
from model.anchors import create_axis_aligned_anchors
from model.loss import PointPillarsLoss
from model.pointpillars import PointPillars


def build_lidar_augmentation_dict(config):
    """Convert config from object created from yaml import to dict readable by dataloader.

    This function takes the augmentation settings contained in the yaml and converts them to a dictionary
    used by the dataloader. The options are flip, rotation, scaling, translation, noise, and shuffle.

    Args:
        config (dict): the dictionary read from a YAML file

    Returns
        dict: Dictionary containing augmentation settings. The options are:
            apply_y_flip: bool, enable/disable flip
            y_flip_prob: float, probability of y_flip being applied 0-1.0
            apply_rotation: bool, enable/disable rotation
            rotation_prob: float, probability of rotation being applied 0-1.0
            min_rotation_angle: float, the minimum possible rotation in radians
            max_rotation_angle: float, the maximum possible rotation in radians
            apply_scaling: bool, enable/disable scaling
            scaling_prob: float, probability of scaling being applied 0-1.0
            min_scale: float, minimum scale factor >0-1.0
            max_scale: float, maximum scale factor >=min_scale-1.0
            apply_translation: bool, enable/disable translation
            translation_prob: bool, probability of translation being applied
            min_translation_x: float, minimum translation about x-axis (+forward for Waymo) in meters
            max_translation_x: float, maximum translation about x-axis in meters
            min_translation_y: float, minimum translation about y-axis (+left for Waymo) in meters
            max_translation_y: float, maximum translation about y-axis in meters
            apply_noise: bool, enable/disable adding noise to data
            noise_prob: float, probability of applying noise augmentations
            point_deviation: float, standard deviation for Gaussian noise applied to the points coordinates
            intensity_deviation: float, standard deviation for Gaussian noise applied to lidar intensity values
            elongation_deviation: float, standard deviation for Gaussian noise applied to lidar elongation values
            apply_shuffle: bool, enable/disable random reordering of point cloud
            shuffle_prob: float, probability of shuffling points 0-1.0
    """
    # This function is a little unwieldy and needs error control.
    lidar_augmentation_dict = {}
    lidar_augmentation_dict["apply_y_flip"] = config["lidar_augmentation_options"]["apply_y_flip"]
    lidar_augmentation_dict["y_flip_prob"] = config["lidar_augmentation_options"]["y_flip_prob"]
    lidar_augmentation_dict["apply_rotation"] = config["lidar_augmentation_options"]["apply_rotation"]
    lidar_augmentation_dict["rotation_prob"] = config["lidar_augmentation_options"]["rotation_prob"]
    lidar_augmentation_dict["min_rotation_angle"] = config["lidar_augmentation_options"]["min_rotation_angle"]
    lidar_augmentation_dict["max_rotation_angle"] = config["lidar_augmentation_options"]["max_rotation_angle"]
    lidar_augmentation_dict["apply_scaling"] = config["lidar_augmentation_options"]["apply_scaling"]
    lidar_augmentation_dict["scaling_prob"] = config["lidar_augmentation_options"]["scaling_prob"]
    lidar_augmentation_dict["min_scale"] = config["lidar_augmentation_options"]["min_scale"]
    lidar_augmentation_dict["max_scale"] = config["lidar_augmentation_options"]["max_scale"]
    lidar_augmentation_dict["apply_translation"] = config["lidar_augmentation_options"]["apply_translation"]
    lidar_augmentation_dict["translation_prob"] = config["lidar_augmentation_options"]["translation_prob"]
    lidar_augmentation_dict["min_translation_x"] = config["lidar_augmentation_options"]["min_translation_x"]
    lidar_augmentation_dict["max_translation_x"] = config["lidar_augmentation_options"]["max_translation_x"]
    lidar_augmentation_dict["min_translation_y"] = config["lidar_augmentation_options"]["min_translation_y"]
    lidar_augmentation_dict["max_translation_y"] = config["lidar_augmentation_options"]["max_translation_y"]
    lidar_augmentation_dict["apply_noise"] = config["lidar_augmentation_options"]["apply_noise"]
    lidar_augmentation_dict["noise_prob"] = config["lidar_augmentation_options"]["noise_prob"]
    lidar_augmentation_dict["point_deviation"] = config["lidar_augmentation_options"]["point_deviation"]
    lidar_augmentation_dict["intensity_deviation"] = config["lidar_augmentation_options"]["intensity_deviation"]
    lidar_augmentation_dict["elongation_deviation"] = config["lidar_augmentation_options"]["elongation_deviation"]
    lidar_augmentation_dict["apply_shuffle"] = config["lidar_augmentation_options"]["apply_shuffle"]
    lidar_augmentation_dict["shuffle_prob"] = config["lidar_augmentation_options"]["shuffle_prob"]
    return lidar_augmentation_dict


def main():
    '''The main function for running training.

    This function loads the YAML config and initializes the dataloader, model, loss, optimizer, and scheduler.
    It also saves checkpoints and logs metrics after each epoch. The current progress is shown using tqdm.

    Command line arguments:
        --config-path: str, path to the YAML file with default value set to config folder
        --resume: if switch is used it will check the output directory and load the most recent epoch found using
            project naming convention (epoch_1.pth, epoch_2.pth,etc)
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="config/pillars.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with open(args.config_path, "r") as f:
        config = yaml.safe_load((f))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}.")
    if torch.cuda.is_available():
        print(f"Training on GPU {torch.cuda.get_device_name(0)}")
    dataset_dir = Path(config["paths"]["dataset_dir"])
    training_output_dir = Path(config["paths"]["training_output_dir"])
    training_output_dir.mkdir(parents=True, exist_ok=True)
    training_log = os.path.join(training_output_dir, "training_log.jsonl")

    datatypes = set(config["dataset"]["datatypes"])
    training_split = config["splits"]["training"]
    samples_per_epoch = config["training_settings"]["samples_per_epoch"]
    use_lidar_augmentation = config["training_settings"]["apply_lidar_augmentation"]

    if use_lidar_augmentation:
        lidar_augmentation_dict = build_lidar_augmentation_dict(config)
    else:
        lidar_augmentation_dict = None
    laser_ids = config["dataset"]["laser_ids"]
    camera_ids = config["dataset"]["camera_ids"]
    include_lidar_second_return = config["dataset"]["include_lidar_second_return"]
    grid_x_min = config["model"]["grid"]["x_min"]
    grid_x_max = config["model"]["grid"]["x_max"]
    grid_y_min = config["model"]["grid"]["y_min"]
    grid_y_max = config["model"]["grid"]["y_max"]
    grid_z_min = config["model"]["grid"]["z_min"]
    grid_z_max = config["model"]["grid"]["z_max"]
    roi = {
        "x_min": grid_x_min,
        "x_max": grid_x_max,
        "y_min": grid_y_min,
        "y_max": grid_y_max,
        "z_min": grid_z_min,
        "z_max": grid_z_max
    }

    batch_size = config["training_settings"]["batch_size"]
    num_workers = config["training_settings"]["num_workers"]
    shuffle = config["training_settings"]["shuffle"]
    pin_memory = config["training_settings"]["pin_memory"]
    persistent_workers = config["training_settings"]["persistent_workers"]
    prefetch_factor = config["training_settings"]["prefetch_factor"]
    training_dataloader = create_dataloader(
        dataset_dir=dataset_dir,
        split=training_split,
        datatypes=datatypes,
        training=True,
        samples_per_epoch=samples_per_epoch,
        lidar_augmentation_dict=lidar_augmentation_dict,
        laser_ids=laser_ids,
        camera_ids=camera_ids,
        include_lidar_second_return=include_lidar_second_return,
        roi=roi,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor
    )
    print(f"Created training dataloader with {len(training_dataloader)} batches.")
    validation_split = config["splits"]["validation"]
    validation_dataloader = create_dataloader(
        dataset_dir=dataset_dir,
        split=validation_split,
        datatypes=datatypes,
        training=False,
        samples_per_epoch=samples_per_epoch,
        lidar_augmentation_dict=None,
        laser_ids=laser_ids,
        camera_ids=camera_ids,
        include_lidar_second_return=include_lidar_second_return,
        roi=roi,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor
    )
    print(f"Created validation dataloader with {len(validation_dataloader)} batches.")
    n_input_features = config["model"]["features"]["n_input_features"]
    n_classes = len(config["model"]["detection"]["classes"])
    pillar_size = config["model"]["grid"]["pillar_size"]
    max_points_pillar = config["model"]["points"]["max_points_pillar"]
    max_pillars = config["model"]["points"]["max_pillars"]
    strides = config["model"]["strides"]
    anchor_configs = config["anchors"]
    anchor_thresholds = config["anchor_thresholds"]
    grid = ((grid_x_max - grid_x_min) / pillar_size, (grid_y_max - grid_y_min) / pillar_size)
    target_grid_size = (int(round(grid[1] / strides[0])), int(round(grid[0] / strides[0])))

    # Convert anchor rotations to tensors
    for anchor_config in anchor_configs:
        anchor_config["rotation"] = torch.tensor(anchor_config["rotation"], dtype=torch.float32, device=device)

    anchors, anchor_class_ids, anchor_positive_thresholds, anchor_negative_thresholds = create_axis_aligned_anchors(
        pillar_size=pillar_size * strides[0],  # scale pillar size to match grid used in head.
        x_min=grid_x_min,
        y_min=grid_y_min,
        grid_dim=target_grid_size,
        anchor_configs=anchor_configs,
        anchor_thresholds=anchor_thresholds,
        device=device
    )

    # The heading weight is used twice for sin cosine heading. This is used to capture direction.
    reg_component_weights = [config["loss"]["regression_component_weights"]["dx"],
                             config["loss"]["regression_component_weights"]["dy"],
                             config["loss"]["regression_component_weights"]["dsize_x"],
                             config["loss"]["regression_component_weights"]["dsize_y"],
                             config["loss"]["regression_component_weights"]["dheading"],
                             config["loss"]["regression_component_weights"]["dheading"]]

    pillars_loss = PointPillarsLoss(
        anchors=anchors,
        anchor_class_ids=anchor_class_ids,
        anchor_positive_thresholds=anchor_positive_thresholds,
        anchor_negative_thresholds=anchor_negative_thresholds,
        classes=config["model"]["detection"]["classes"],
        device=device,
        cls_loss_weight=config["loss"]["weights"]["cls_loss"],
        reg_loss_weight=config["loss"]["weights"]["reg_loss"],
        reg_component_weights=reg_component_weights,
        focal_alpha=config["loss"]["focal_values"]["class_alphas"],
        focal_gamma=config["loss"]["focal_values"]["gamma"],
        l_one_beta=config["loss"]["l1"]["beta"],
        feature_space=target_grid_size
    )
    pillars_loss = pillars_loss.to(device)
    model = PointPillars(
        n_input_features=n_input_features,
        n_classes=n_classes,
        n_anchors=len(anchor_class_ids),
        x_min=grid_x_min,
        x_max=grid_x_max,
        y_min=grid_y_min,
        y_max=grid_y_max,
        pillar_size=pillar_size,
        max_points_pillar=max_points_pillar,
        max_pillars=max_pillars,
        strides=strides,
        pillar_subsample_block_size=config["model"]["points"]["subsample_block_size"],
        include_intensity=config["model"]["features"]["intensity"],
        include_elongation=config["model"]["features"]["elongation"],
        intensity_norm=config["model"]["normalization"]["intensity"],
        elongation_norm=config["model"]["normalization"]["elongation"],
        device=device
    )
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=config["optimizer"]["lr"],
        betas=(config["optimizer"]["beta_one"], config["optimizer"]["beta_two"]),
        eps=config["optimizer"]["eps"],
        weight_decay=config["optimizer"]["weight_decay"]
    )
    scaler = GradScaler("cuda")

    n_batches = len(training_dataloader)
    n_epochs = config["training_settings"]["epochs"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer=optimizer,
        max_lr=config['scheduler']["max_lr"],
        total_steps=n_epochs * n_batches,
        pct_start=config["scheduler"]["pct_start"],
        anneal_strategy=config["scheduler"]["anneal_strategy"],
        cycle_momentum=config["scheduler"]["cycle_momentum"],
        base_momentum=config["scheduler"]["base_momentum"],
        max_momentum=config["scheduler"]["max_momentum"],
        div_factor=config["scheduler"]["div_factor"],
        final_div_factor=config["scheduler"]["final_div_factor"],
        three_phase=config["scheduler"]["three_phase"],
        last_epoch=-1
    )
    max_norm = config["training_settings"]["max_norm"]

    init_epoch = 1
    min_validation_loss = float("inf")
    best_epoch = None
    if args.resume:
        checkpoints = [f for f in os.listdir(training_output_dir) if f.startswith("epoch_") and f.endswith(".pth")]
        if checkpoints:
            last_epoch = max([int(c.split("_")[1].split(".")[0]) for c in checkpoints])
            path = os.path.join(training_output_dir, f"epoch_{last_epoch}.pth")
            checkpoint = torch.load(path)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
            init_epoch = checkpoint["epoch"] + 1
            training_log_path = os.path.join(training_output_dir, "training_log.jsonl")
            if os.path.exists(training_log_path):
                with open(training_log_path, "r") as f:
                    for l in f:
                        try:
                            entry = json.loads(l.strip())
                            if "validation_total_loss" in entry:
                                if entry["validation_total_loss"] < min_validation_loss:
                                    min_validation_loss = entry["validation_total_loss"]
                                    best_epoch = entry["epoch"]
                        except KeyError:
                            continue
            print(f"Minimum validation loss {min_validation_loss} found during epoch {best_epoch}")
            print(f"Resuming from checkpoint at epoch {last_epoch}.")
        else:
            print(f"No checkpoints found in {training_output_dir}. Starting training from epoch 1.")

    print("Beginning PointPillars training.")
    for epoch in range(init_epoch, n_epochs + 1):
        print(f"Training epoch {epoch}. Current lr is {optimizer.param_groups[0]['lr']}")
        training_loss = {
            "total_loss": 0.,
            "cls_loss": 0.,
            "reg_loss": 0.
        }
        best_epoch = False
        model.train()
        pbar = tqdm(training_dataloader, desc=f"Training epoch {epoch}")
        n_training_batches = len(training_dataloader)
        for batch_idx, batch in enumerate(pbar):
            batch_size = batch["batch_size"]
            if batch_size == 0:
                continue
            points = batch["points"].to(device)
            gt_boxes = batch["bboxes_3d"].to(device)
            gt_labels = batch["labels_3d"].to(device)
            with autocast("cuda"):
                predictions = model(points, batch_size)
                loss = pillars_loss(predictions, gt_boxes, gt_labels)

            optimizer.zero_grad()
            scaler.scale(loss["total_loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            training_loss["total_loss"] += loss["total_loss"].item()
            training_loss["cls_loss"] += loss["cls_loss"].item()
            training_loss["reg_loss"] += loss["reg_loss"].item()
            pbar.set_postfix({
                "total_loss": loss["total_loss"].item(),
                "cls_loss": loss["cls_loss"].item(),
                "reg_loss": loss["reg_loss"].item()
            })
        for key in training_loss:
            training_loss[key] /= n_training_batches
        print(f"Training completed for epoch {epoch}.")
        print("Average losses per batch:")
        print(f"total loss: {training_loss['total_loss']}")
        print(f"cls loss: {training_loss['cls_loss']}")
        print(f"reg loss: {training_loss['reg_loss']}")

        validation_loss = {
            "total_loss": 0.,
            "cls_loss": 0.,
            "reg_loss": 0.
        }
        n_validation_batches = len(validation_dataloader)
        model.eval()
        with torch.no_grad():
            pbar = tqdm(validation_dataloader, desc=f"Validating epoch {epoch}")
            for batch_idx, batch in enumerate(pbar):
                batch_size = batch["batch_size"]
                if batch_size == 0:
                    continue
                points = batch["points"].to(device)
                gt_boxes = batch["bboxes_3d"].to(device)
                gt_labels = batch["labels_3d"].to(device)
                with autocast("cuda"):
                    predictions = model(points, batch_size)
                    loss = pillars_loss(predictions, gt_boxes, gt_labels)
                validation_loss["total_loss"] += loss["total_loss"].item()
                validation_loss["cls_loss"] += loss["cls_loss"].item()
                validation_loss["reg_loss"] += loss["reg_loss"].item()
                pbar.set_postfix({
                    "total_loss": loss["total_loss"].item(),
                    "cls_loss": loss["cls_loss"].item(),
                    "reg_loss": loss["reg_loss"].item()
                })
        for key in validation_loss:
            validation_loss[key] /= n_validation_batches
        if validation_loss["total_loss"] < min_validation_loss:
            min_validation_loss = validation_loss["total_loss"]
            best_epoch = True
        print(f"Validation completed for epoch {epoch}.")
        print("Average losses per batch:")
        print(f"total loss: {validation_loss['total_loss']}")
        print(f"cls loss: {validation_loss['cls_loss']}")
        print(f"reg loss: {validation_loss['reg_loss']}")

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "training_total_loss": training_loss["total_loss"],
            "training_cls_loss": training_loss["cls_loss"],
            "training_reg_loss": training_loss["reg_loss"],
            "validation_total_loss": validation_loss["total_loss"],
            "validation_cls_loss": validation_loss["cls_loss"],
            "validation_reg_loss": validation_loss["reg_loss"]
        }, os.path.join(training_output_dir, f"epoch_{epoch}.pth"))

        with open(training_log, "a") as f:
            f.write(json.dumps({
                "epoch": epoch,
                "training_total_loss": training_loss["total_loss"],
                "training_cls_loss": training_loss["cls_loss"],
                "training_reg_loss": training_loss["reg_loss"],
                "validation_total_loss": validation_loss["total_loss"],
                "validation_cls_loss": validation_loss["cls_loss"],
                "validation_reg_loss": validation_loss["reg_loss"],
                "best_epoch": best_epoch,
                "lr": optimizer.param_groups[0]['lr'],
                "onecyclelr_step": scheduler.last_epoch
            }) + "\n")

    print("PointPillars training completed.")


if __name__ == "__main__":
    main()
