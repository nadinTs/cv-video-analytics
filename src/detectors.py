import cv2
from deepface import DeepFace

class FaceDetector:
    def __init__(self):
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError("Не удалось загрузить Haar cascade")
        print("Детектор лиц Haar Cascade загружен")

    def detect_faces(self, image):
        """Обнаруживает лица внутри области кадра"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            results = []
            for (x, y, w, h) in faces:
                results.append({
                    'bbox': (x, y, x + w, y + h),
                    'confidence': 0.9
                })
            return results
        except Exception as e:
            print(f"Ошибка детекции лиц: {e}")
            return []

class DeepFaceAnalyzer:
    def __init__(self):
        print("DeepFace анализатор инициализирован")

    def analyze_face(self, face_image):
        """Анализ лица напрямую в оперативной памяти"""
        try:
            analysis = DeepFace.analyze(
                img_path=face_image,
                actions=['age', 'gender', 'emotion'],
                enforce_detection=False,
                silent=True
            )
            
            if isinstance(analysis, list) and len(analysis) > 0:
                result = analysis[0]
                
                dominant_gender = result.get('dominant_gender', 'Unknown')
                gender_dict = result.get('gender', {})
                gender_score = gender_dict.get(dominant_gender, 0.0) / 100.0

                dominant_emotion = result.get('dominant_emotion', 'Neutral')
                emotion_dict = result.get('emotion', {})
                emotion_score = emotion_dict.get(dominant_emotion, 0.0) / 100.0

                return {
                    'age': int(result.get('age', 0)),
                    'gender': dominant_gender,
                    'gender_score': gender_score,
                    'emotion': dominant_emotion,
                    'emotion_score': emotion_score
                }
        except Exception as e:
            print(f"Ошибка анализа DeepFace: {e}")
        return None
