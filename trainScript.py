from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolov8n.pt")  # Загружаем предобученную YOLOv8n
    model.train(
        data=r"C:\Users\-\PycharmProjects\CarDetections\my_dataset_yolo\dataset.yaml",
        epochs=50,
        imgsz=640,
        device=0,
        amp=False,
    )