import urllib.request
import os

# Modelo CNN (SSD ResNet-10) da OpenCV para detecção facial
PROTOTXT_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
CAFFEMODEL_URL = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

os.makedirs("models", exist_ok=True)

print("Baixando deploy.prototxt...")
urllib.request.urlretrieve(PROTOTXT_URL, "models/deploy.prototxt")
print("Baixando res10_300x300_ssd_iter_140000.caffemodel...")
urllib.request.urlretrieve(CAFFEMODEL_URL, "models/res10_300x300_ssd_iter_140000.caffemodel")
print("Modelos baixados com sucesso!")
