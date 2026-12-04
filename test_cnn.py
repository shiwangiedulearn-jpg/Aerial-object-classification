from PIL import Image

from utils.cnn_predict import (
    load_cnn_model,
    predict_cnn_image
)

model = load_cnn_model()

image = Image.open("data/test/bird/0b2724a2e00c883b_jpg.rf.99d78b8b4ce0b31ebc4c6d3ab2efd0fb.jpg")

result = predict_cnn_image(model, image)

print(result)