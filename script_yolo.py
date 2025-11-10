from ultralytics import YOLO
import cv2

model = YOLO("best.pt")  # your trained weights
img = cv2.imread("/Users/I325571/Desktop/IMG_1138.jpeg")
res = model(img,max_det=1)[0]

if len(res.obb):
    # pick highest-confidence detection
    i = res.obb.conf.argmax().item()
    x1,y1,x2,y2 = res.obb.xyxy[i].cpu().numpy().astype(int)
    crop = img[y1:y2, x1:x2]
    cv2.imwrite('barcode_crop.jpg', crop)
