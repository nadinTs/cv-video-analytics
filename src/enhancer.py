import os
import cv2
import numpy as np
import config
from downloader import download_superres_models

class VideoEnhancer:
    def __init__(self, model_filename=config.SUPER_RES_MODEL, scale=config.SUPER_RES_SCALE):
        self.enhancer = None
        self.scale = scale
        self.is_loaded = False
        
        print("Проверка моделей сверхразрешения...")
        available_paths = download_superres_models()
        
        target_path = os.path.join(config.MODELS_DIR, model_filename)
        
        if target_path not in available_paths and available_paths:
            target_path = available_paths
            print(f"Запрошенная модель недоступна. Используем: {os.path.basename(target_path)}")
        
        self.superres_available = self._init_superres(target_path)
        if not self.superres_available:
            print("→ Используются встроенные методы улучшения качества (Fallback)")

    def _init_superres(self, model_path):
        try:
            if not hasattr(cv2, 'dnn_superres'):
                print("✗ Модуль dnn_superres недоступен. Нужен: pip install opencv-contrib-python")
                return False
            
            if not os.path.exists(model_path) or os.path.getsize(model_path) < 1000:
                return False
            
            self.enhancer = cv2.dnn_superres.DnnSuperResImpl_create()
            self.enhancer.readModel(model_path)
            
            model_type = "espcn"
            fn_lower = os.path.basename(model_path).lower()
            if "edsr" in fn_lower:
                model_type = "edsr"
            elif "fsrcnn" in fn_lower:
                model_type = "fsrcnn"
            elif "lapsrn" in fn_lower:
                model_type = "lapsrn"
            
            self.enhancer.setModel(model_type, self.scale)
            self.is_loaded = True
            print(f"✓ Модель {model_type} x{self.scale} загружена")
            return True
        except Exception as e:
            print(f"✗ Ошибка инициализации ИИ-улучшения: {e}")
            return False

    def enhance_face_region(self, face_roi):
        if face_roi.size == 0:
            return face_roi
            
        if self.is_loaded and self.enhancer is not None:
            try:
                # Если лицо слишком маленькое, апскейлим нейросетью
                if face_roi.shape[0] < 100 or face_roi.shape[1] < 100:
                    return self.enhancer.upsample(face_roi)
            except Exception as e:
                print(f"Ошибка ИИ-улучшения лица: {e}")
        
        return self._enhance_face_quality(face_roi)

    def _enhance_face_quality(self, face_roi):
        try:
            if face_roi.size == 0:
                return face_roi
            denoised = cv2.fastNlMeansDenoisingColored(face_roi, None, 10, 10, 7, 21)
            lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
            lab_planes = list(cv2.split(lab))
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab_planes[0] = clahe.apply(lab_planes[0])
            lab = cv2.merge(lab_planes)
            contrast_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
            return cv2.filter2D(contrast_enhanced, -1, kernel)
        except Exception as e:
            print(f"Ошибка улучшения качества лица: {e}")
            return face_roi
