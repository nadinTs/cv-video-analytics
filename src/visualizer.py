import cv2

class Visualizer:
    @staticmethod
    def draw_person(frame, x1, y1, x2, y2, idx):
        """Рисует рамку вокруг человека"""
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f'Person {idx}', (x1, y1-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    @staticmethod
    def draw_face_attributes(frame, fx1, fy1, fx2, fy2, attrs):
        """Рисует рамку лица и блок текста с атрибутами"""
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (255, 0, 0), 2)
        
        gender_text = f"{attrs['gender']}: {attrs['gender_score']:.2f}"
        age_text = f"Age: {attrs['age']}"
        emotion_text = f"{attrs['emotion']}: {attrs['emotion_score']:.2f}"
        
        y_offset = fy1 - 10
        cv2.putText(frame, gender_text, (fx1, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(frame, age_text, (fx1, y_offset - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        cv2.putText(frame, emotion_text, (fx1, y_offset - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

    @staticmethod
    def draw_system_info(frame, faces_count):
        """Рисует системную плашку в углу экрана"""
        cv2.putText(frame, f"Faces: {faces_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
