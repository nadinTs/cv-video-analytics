import time
import cv2
from ultralytics import YOLO
from detectors import FaceDetector, DeepFaceAnalyzer
from enhancer import VideoEnhancer
from visualizer import Visualizer
import config

class AnalyticsPipeline:
    def __init__(self):
        self.video_enhancer = VideoEnhancer(config.SUPER_RES_MODEL, config.SUPER_RES_SCALE)
        self.person_detector = YOLO(config.YOLO_MODEL_PATH)
        self.face_detector = FaceDetector()
        self.face_analyzer = DeepFaceAnalyzer()
        
        self.last_analysis_times = {}
        self.current_attributes = {}

    def process_frame(self, frame):
        """Основной конвейер обработки кадра"""
        display_frame = frame.copy()
        current_time = time.time()
        faces_found = 0
        
        try:
            results = self.person_detector(frame, classes=[0], verbose=False, conf=config.YOLO_CONFIDENCE)

            detections = results[0].boxes
        except Exception as e:
            print(f"Ошибка YOLO: {e}")
            detections = []

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = map(int, det.xyxy[0].cpu().numpy())
            Visualizer.draw_person(display_frame, x1, y1, x2, y2, i + 1)
            
            person_roi = frame[y1:y2, x1:x2]
            if person_roi.size == 0:
                continue
            
            faces = self.face_detector.detect_faces(person_roi)
            faces_found += len(faces)
            
            for j, face in enumerate(faces):
                fx1, fy1, fx2, fy2 = face['bbox']
                abs_fx1, abs_fy1 = x1 + fx1, y1 + fy1
                abs_fx2, abs_fy2 = x1 + fx2, y1 + fy2
                
                # Вырезаем лицо с отступами
                face_y1 = max(0, abs_fy1 - config.FACE_MARGIN)
                face_y2 = min(frame.shape[0], abs_fy2 + config.FACE_MARGIN)
                face_x1 = max(0, abs_fx1 - config.FACE_MARGIN)
                face_x2 = min(frame.shape[1], abs_fx2 + config.FACE_MARGIN)
                
                face_roi = frame[face_y1:face_y2, face_x1:face_x2]
                if face_roi.size == 0:
                    continue
                
                # Улучшение и изменение размера
                enhanced_face = self.video_enhancer.enhance_face_region(face_roi)
                try:
                    face_resized = cv2.resize(enhanced_face, (150, 150))
                except:
                    face_resized = enhanced_face
                
                # Ограничение частоты анализа DeepFace
                face_key = f"person_{i}_face_{j}"
                last_time = self.last_analysis_times.get(face_key, 0)
                
                if current_time - last_time > config.ANALYSIS_INTERVAL:
                    attributes = self.face_analyzer.analyze_face(face_resized)
                    if attributes:
                        self.current_attributes[face_key] = attributes
                        self.last_analysis_times[face_key] = current_time
                
                # Отрисовка атрибутов лица
                if face_key in self.current_attributes:
                    Visualizer.draw_face_attributes(
                        display_frame, abs_fx1, abs_fy1, abs_fx2, abs_fy2, 
                        self.current_attributes[face_key]
                    )
        
        Visualizer.draw_system_info(display_frame, faces_found)
        return display_frame
