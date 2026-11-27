from detector import load_detector, detect_image
import cv2


model = load_detector()


image = cv2.imread(
    "data/clean/car.jpg"
)


image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)


results = detect_image(
    image,
    model
)


for box in results[0].boxes:

    label = model.names[int(box.cls[0])]
    confidence = float(box.conf[0])

    print(
        label,
        confidence
    )