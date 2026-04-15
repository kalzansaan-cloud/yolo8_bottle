from ultralytics import YOLO

# Load a model
model = YOLO(r"sayan_yolo_redbull\runs\detect\redbull_3classes3\weights\best.pt")  # pretrained YOLO26n model

# Run batched inference on a list of images
results = model(["test/16.jpeg","test/33.jpg","test/18.jpg","test/19.jpg","test/14.jpg","test/15.jpg"])  # return a list of Results objects

# Process results list
for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    result.show()  # display to screen
    result.save(filename="result.jpg")  # save to disk