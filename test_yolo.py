# 1. IMPORT LIBRARY
# Mengimpor YOLO dari Ultralytics
from ultralytics import YOLO

# 2. INISIALISASI MODEL YOLO

# Memuat model YOLO versi nano
model = YOLO("yolo26n.pt")

# 3. MENAMPILKAN INFORMASI MODEL

# Menampilkan nama kelas yang bisa dideteksi
print("Model YOLO berhasil dimuat!")
print("Daftar kelas objek:")

for nomor, nama in model.names.items():
    print(nomor, nama)