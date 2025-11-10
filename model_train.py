from ultralytics import YOLO

# Load a model
model = YOLO("yolo11n-obb.pt")  # load a pretrained model (recommended for training)

# Train the model with MPS
results = model.train(
    data="tyre_obb/data.yaml",   # <-- path to your unzipped data.yaml
    imgsz=1024,                  # OBB benefits from a larger size for small barcodes
    epochs=100,
    batch=8,                     # adjust based on VRAM/RAM
    device="mps",                # Apple Silicon
    workers=0,                   # MPS often happier with low workers
    patience=20,                 # early stop
    cos_lr=True,                 # nicer LR schedule
)