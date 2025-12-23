from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    # Training parameters
    model.train(
        data="datasets/data.yaml",   # path ke dataset
        epochs=50,                  # jumlah epoch
        batch=8,                    # batch size
        imgsz=640,                  # size input gambar
        device=0,                   # GPU pertama, "cpu" jika tidak ada GPU
        project="runs",             # folder output
        name="ppe_yolov8",          # nama experiment
        pretrained=True,            # pakai pretrained weight
        patience=10,                # early stopping jika metric tidak naik 5 epoch
        save_period=50,             # simpan checkpoint tiap epoch
        workers=8,                  # jumlah worker CPU
        verbose=True,               # tampilkan log di terminal

        lr0=0.001,
        optimizer='Adam'
    )

if __name__ == "__main__":
    main()
