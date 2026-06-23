import os

# Пути к файлам
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')

YOLO_MODEL_PATH = os.path.join(MODELS_DIR, 'yolov8n.pt')
SUPER_RES_MODEL = "ESPCN_x4.pb"
SUPER_RES_SCALE = 4

# Настройки аналитики
ANALYSIS_INTERVAL = 3.0  # Частота анализа лица в секундах
FACE_MARGIN = 15         # Отступ вокруг лица для вырезания
YOLO_CONFIDENCE = 0.5    # Порог уверенности для YOLO
