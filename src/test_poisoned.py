from ultralytics import YOLO


model = YOLO("yolov8n.pt")


image_path = "data/poisoned/car_targeted_poisoned.jpg"


results = model(image_path)


for result in results:

    for box in result.boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        label = model.names[cls]

        print("----------------")
        print("Object:", label)
        print("Confidence:", round(conf, 4))