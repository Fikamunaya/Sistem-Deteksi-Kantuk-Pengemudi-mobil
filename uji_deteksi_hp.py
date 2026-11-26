import cv2
from ultralytics import YOLO

# 2. INISIALISASI MODEL YOLO

# Memuat model YOLO
model = YOLO("yolo26s.pt")

# 3. INISIALISASI KAMERA

# Membuka webcam
kamera = cv2.VideoCapture(0)

# 4. PROSES DETEKSI HP

while kamera.isOpened():

    # Mengambil gambar dari kamera
    berhasil, frame = kamera.read()

    if not berhasil:
        break

    # Membalik gambar agar seperti cermin
    frame = cv2.flip(frame, 1)

    # Mendeteksi objek dengan batas confidence 40%
    # Mendeteksi objek dengan ukuran gambar lebih ringan
    hasil = model(
        frame,
        conf=0.40,
        imgsz=640,
        verbose=False
    )

    # Menggambar kotak deteksi
    frame_hasil = hasil[0].plot()

    # Menampilkan hasil kamera
    cv2.imshow("Uji Deteksi HP", frame_hasil)

    # Keluar dengan menekan tombol Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# 5. MENUTUP KAMERA

kamera.release()
cv2.destroyAllWindows()