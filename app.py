import io
import os
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response, JSONResponse
from ultralytics import YOLO
from fastapi import Request
MODEL_PATH = os.getenv("MODEL_PATH", "best.pt")
CONF = float(os.getenv("CONF", "0.25"))
IMGSZ = int(os.getenv("IMGSZ", "640"))

app = FastAPI(title="Barcode Crop API")
model = YOLO(MODEL_PATH)   # load once

def _np_from_bytes(b: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(b)).convert("RGB")  # RGB
        return np.array(img)  # HxWx3 uint8
    except Exception as e:
        raise ValueError(f"Bad image: {e}")

def _best_crop(img_np: np.ndarray):
    res = model(img_np, imgsz=IMGSZ, conf=CONF, verbose=False, max_det=1)[0]
    if not len(res.obb):
        return None, None
    i = int(res.obb.conf.argmax().item())
    x1, y1, x2, y2 = res.obb.xyxy[i].cpu().numpy().astype(int)
    h, w = img_np.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = img_np[y1:y2, x1:x2]
    return crop, (float(x1), float(y1), float(x2), float(y2),
                  float(res.obb.conf[i].item()))

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/crop")
async def crop(file: UploadFile = File(...)):
    try:
        content = await file.read()
        img_np = _np_from_bytes(content)
        crop_np, info = _best_crop(img_np)
        if crop_np is None:
            raise HTTPException(status_code=404, detail="No barcode detected")

        # encode JPEG with Pillow
        crop_img = Image.fromarray(crop_np)
        buf = io.BytesIO()
        crop_img.save(buf, format="JPEG", quality=92)
        buf.seek(0)
        headers = {"X-BBox": str(info)}
        return Response(content=buf.getvalue(), media_type="image/jpeg", headers=headers)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/crop/raw")
async def crop_raw(request: Request):
    try:
        content = await request.body()  # raw bytes
        img_np = _np_from_bytes(content)
        crop_np, info = _best_crop(img_np)
        if crop_np is None:
            raise HTTPException(status_code=404, detail="No barcode detected")
        from PIL import Image
        import io
        buf = io.BytesIO()
        Image.fromarray(crop_np).save(buf, format="JPEG", quality=92)
        buf.seek(0)
        return Response(content=buf.getvalue(), media_type="image/jpeg",
                        headers={"X-BBox": str(info)})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/crop/json")
async def crop_json(file: UploadFile = File(...)):
    import base64
    try:
        content = await file.read()
        img_np = _np_from_bytes(content)
        crop_np, (x1, y1, x2, y2, conf) = _best_crop(img_np)
        if crop_np is None:
            return JSONResponse({"found": False})

        crop_img = Image.fromarray(crop_np)
        buf = io.BytesIO()
        crop_img.save(buf, format="JPEG", quality=92)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {
            "found": True,
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "confidence": conf,
            "crop_base64": f"data:image/jpeg;base64,{b64}",
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
