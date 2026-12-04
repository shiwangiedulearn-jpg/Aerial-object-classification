
from PIL import Image
from utils.yolo_predict import (
    load_yolo_model,
    predict_yolo_image
)

model = load_yolo_model()

image = Image.open("yolo_dataset\\test\\images\\0bbcb99369618095_jpg.rf.70759a614d1e889ae775e3b8350f9a22.jpg")

result = predict_yolo_image(model, image)

print("Total objects:", result["total_objects"])
print("Object counts:", result["object_counts"])
print("Detections:", result["detections"])

Image.fromarray(
    result["annotated_image"]
).save("yolo_test_output.jpg")
