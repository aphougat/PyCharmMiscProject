from ultralytics import YOLO

# Load your finetuned model
model = YOLO("best.pt")

# Perform object detection on an image
results = model("/Users/I325571/Desktop/IMG_1137.jpeg", max_det=1)

print(results[0].obb)
# Optionally, visualize the results
results[0].show()
