import shutil

from ultralytics import YOLO

from src.constants import DET_BATCH, DET_EPOCHS, DET_IMGSZ, DET_MODEL, DET_RESUME, DETECTOR_PATH, DETECTOR_LAST_PATH,  MODELS_DIR, RUNS_DIR, YOLO_DIR


def save_to_models(trainer):
    MODELS_DIR.mkdir(exist_ok=True)
    if trainer.best.exists():
        shutil.copy(trainer.best, DETECTOR_PATH)
    if trainer.last.exists():
        shutil.copy(trainer.last, DETECTOR_LAST_PATH)

if __name__ == "__main__":       # required on Windows: YOLO loads data with multiple processes
    weights = DETECTOR_PATH if (DET_RESUME and DETECTOR_PATH.exists()) else DET_MODEL
    model = YOLO(weights)      # COCO-pretrained, downloaded on first use
    model.add_callback("on_fit_epoch_end", save_to_models)
    model.train(
        data=str(YOLO_DIR / "data.yaml"),
        imgsz=DET_IMGSZ,
        epochs=DET_EPOCHS,
        batch=DET_BATCH,
        project=str(RUNS_DIR),
        name="detector",
        exist_ok=True,  # always write into the single runs/detector folder
    )
