FROM python:3.11-slim

# System deps for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender1 libgl1\
    && rm -rf /var/lib/apt/lists/*

ENV APP_HOME /app
WORKDIR $APP_HOME

COPY requirements.txt .
COPY app.py .
COPY best.pt .
RUN pip install --no-cache-dir -r requirements.txt

#RUN pip install --no-cache-dir -r requirements.txt \
# && python - <<'PY'
#import cv2, sys
#print("✅ OpenCV (headless) loaded:", cv2.__version__)
#PY

# Copy your weights into the image (or mount at runtime)
# COPY YOLOV8s_Barcode_Detection.pt /app/YOLOV8s_Barcode_Detection.pt

ENV MODEL_PATH=/app/best.pt
ENV OMP_NUM_THREADS=1
ENV NUMEXPR_MAX_THREADS=1
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
