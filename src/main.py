import cv2
from pipeline import AnalyticsPipeline

def main():
    print("=== Запуск CV Video Analytics на Mac M1 ===")
    pipeline = AnalyticsPipeline()
    
    # Для Mac иногда нужно перебирать индексы (0 или 1), если встроенная камера FaceTime не запускается
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Пробуем альтернативный индекс камеры...")
        cap = cv2.VideoCapture(1)
        
    if not cap.isOpened():
        print("Ошибка: встроенная камера FaceTime недоступна. Проверьте разрешения в Системных настройках Mac.")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Ошибка получения кадра")
            break
        
        frame = cv2.flip(frame, 1)
        processed_frame = pipeline.process_frame(frame)
        
        cv2.imshow('CV Video Analytics', processed_frame)
        
        # На Mac раскладка клавиатуры ДОЛЖНА быть английской, иначе 'q' не сработает
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    # Дополнительный фикс для Mac, чтобы окна закрывались мгновенно и не зависали
    for i in range(5):
        cv2.waitKey(1)

if __name__ == "__main__":
    main()
