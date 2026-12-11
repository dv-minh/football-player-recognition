import shutil

import torch
from ultralytics import YOLO

from src.constants import (DET_BATCH, DET_EPOCHS, DET_IMGSZ, DET_MODEL, DET_RESUME, DETECTOR_PATH,
                           DETECTOR_RUN_DIR, DETECTOR_RUN_LAST_PATH, MODELS_DIR, YOLO_DIR)


def copy_best_to_models(trainer):
    """After every epoch: copy YOLO's best.pt to models/, so stopping early still leaves a model."""
    if trainer.best.exists():
        shutil.copy(trainer.best, DETECTOR_PATH)


def unfinished_run_epochs():
    """(epochs done, epochs planned) of the run in runs/detector, or None if there is no unfinished run.
    When a run finishes, YOLO removes the optimizer from last.pt, so it can no longer be resumed."""
    if not DETECTOR_RUN_LAST_PATH.exists():
        return None
    checkpoint = torch.load(DETECTOR_RUN_LAST_PATH, map_location="cpu", weights_only=False)
    if checkpoint.get("optimizer") is None:
        return None
    epochs_done = checkpoint["epoch"] + 1                 # YOLO stores the last finished epoch, counted from 0
    epochs_planned = checkpoint["train_args"]["epochs"]
    return epochs_done, epochs_planned


if __name__ == "__main__":       # required on Windows: YOLO loads data with several processes
    MODELS_DIR.mkdir(exist_ok=True)
    run_epochs = unfinished_run_epochs() if DET_RESUME else None

    if run_epochs is not None:
        # Continue the same run: epoch count, optimizer and learning rate go on where they stopped
        epochs_done, epochs_planned = run_epochs
        print(f"Resuming from epoch {epochs_done + 1}/{epochs_planned}")
        model = YOLO(DETECTOR_RUN_LAST_PATH)
        model.add_callback("on_fit_epoch_end", copy_best_to_models)
        model.train(resume=True)          # every other setting is read from the checkpoint
    else:
        # New run: epochs start at 1
        if DET_RESUME and DETECTOR_PATH.exists():
            weights = DETECTOR_PATH
        else:
            weights = DET_MODEL
        print(f"New run from {weights}")
        model = YOLO(weights)
        model.add_callback("on_fit_epoch_end", copy_best_to_models)
        model.train(
            data=str(YOLO_DIR / "data.yaml"),
            imgsz=DET_IMGSZ,
            epochs=DET_EPOCHS,
            batch=DET_BATCH,
            project=str(DETECTOR_RUN_DIR.parent),
            name=DETECTOR_RUN_DIR.name,
            exist_ok=True,           # always write into the single runs/detector folder
        )
