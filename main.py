# 1. IMPORT LIBRARY
import cv2
import mediapipe as mp
import numpy as np
import math
import time
import winsound
import threading
from ultralytics import YOLO

# 2. VARIABEL DETEKSI MATA
# Batas nilai EAR untuk mendeteksi mata tertutup
threshold_ear = 0.20

# Menyimpan waktu ketika mata mulai tertutup
waktu_mata_tertutup = None

# Batas durasi mata tertutup untuk mendeteksi kantuk
batas_kantuk = 0.7

# Mengatur waktu dan interval alarm kantuk
waktu_alarm_terakhir = None
interval_alarm = 10

# VARIABEL DETEKSI TIDAK BERKEDIP

# Batas waktu mata tidak berkedip
batas_tidak_berkedip = 10

# Menyimpan waktu terakhir mata terdeteksi terbuka
waktu_terakhir_berkedip = time.time()

# Menandai apakah peringatan tidak berkedip sedang aktif
peringatan_tidak_berkedip = False

# Menandai kondisi mata pada frame sebelumnya
mata_sebelumnya_tertutup = False

# 3. VARIABEL DETEKSI MULUT

# Batas nilai MAR untuk mendeteksi mulut terbuka
threshold_mar = 0.35

# Menyimpan waktu ketika mulut mulai terbuka
waktu_mulut_terbuka = None

# Batas durasi mulut terbuka untuk dianggap menguap
batas_menguap = 1.0

# Menghitung jumlah kejadian menguap
jumlah_menguap = 0

# Menandai kondisi mulut sedang menguap
sedang_menguap = False

# Mengatur waktu dan durasi peringatan menguap
waktu_peringatan_menguap = None
durasi_peringatan_menguap = 3

# 4. VARIABEL DETEKSI KEPALA

# Batas sudut kepala untuk mendeteksi gerakan menoleh
threshold_yaw = 25

# Batas durasi kepala menoleh
batas_menoleh = 0.5

# Menyimpan waktu ketika kepala mulai menoleh
waktu_mulai_menoleh = None

# Menandai kondisi kepala sedang menoleh
sedang_menoleh = False

# Menghitung jumlah kejadian kurang fokus
jumlah_kurang_fokus = 0

# Mengatur waktu dan durasi peringatan kurang fokus
waktu_peringatan_fokus = None
durasi_peringatan_fokus = 3

# VARIABEL KALIBRASI DETEKSI KEPALA MENUNDUK

# Menentukan jumlah sampel untuk kalibrasi posisi normal
jumlah_sampel_kalibrasi = 60

# Menyimpan sampel sudut Pitch saat kepala tegak
data_pitch_normal = []

# Menyimpan nilai Pitch normal setelah kalibrasi
pitch_normal = None

# Menandai apakah kalibrasi sudah selesai
kalibrasi_pitch_selesai = False

# Batas perubahan sudut untuk mendeteksi kepala menunduk
threshold_pitch_delta = 8

# Batas durasi kepala menunduk
batas_menunduk = 1.0

# Menyimpan waktu awal kepala menunduk
waktu_mulai_menunduk = None

# Menandai kondisi kepala sedang menunduk
sedang_menunduk = False

# Menghitung jumlah kejadian kepala menunduk
jumlah_kepala_menunduk = 0

# 4A. VARIABEL DETEKSI HP

# Nomor kelas cell phone pada model COCO
kelas_hp = 67

# Batas keyakinan deteksi HP
confidence_hp = 0.40

# Ukuran gambar untuk proses deteksi YOLO
ukuran_gambar_yolo = 640

# Mengatur interval deteksi agar pemrosesan lebih ringan
interval_deteksi_hp = 3
penghitung_frame = 0

# Menyimpan hasil deteksi HP
hasil_deteksi_hp = None
hp_terdeteksi = False

# 5. FUNGSI PERHITUNGAN JARAK

# Fungsi menghitung jarak antara dua titik
def hitung_jarak(titik1, titik2):
    return math.sqrt(
        (titik2.x - titik1.x) ** 2 +
        (titik2.y - titik1.y) ** 2
    )


# 6. FUNGSI DETEKSI MATA (EAR)

# Fungsi menghitung Eye Aspect Ratio
def hitung_ear(wajah, indeks_mata):

    # Mengambil enam titik landmark mata
    p1 = wajah[indeks_mata[0]]
    p2 = wajah[indeks_mata[1]]
    p3 = wajah[indeks_mata[2]]
    p4 = wajah[indeks_mata[3]]
    p5 = wajah[indeks_mata[4]]
    p6 = wajah[indeks_mata[5]]

    # Menghitung jarak vertikal mata
    jarak_vertikal1 = hitung_jarak(p2, p6)
    jarak_vertikal2 = hitung_jarak(p3, p5)

    # Menghitung jarak horizontal mata
    jarak_horizontal = hitung_jarak(p1, p4)

    # Menghitung nilai EAR
    ear = (
        jarak_vertikal1 + jarak_vertikal2
    ) / (2 * max(jarak_horizontal, 1e-6))

    return ear

# 7. FUNGSI DETEKSI MULUT (MAR)

# Fungsi menghitung Mouth Aspect Ratio
def hitung_mar(wajah):

    # Mengambil titik-titik pada bagian mulut
    titik_atas = wajah[13]
    titik_bawah = wajah[14]
    titik_kiri = wajah[61]
    titik_kanan = wajah[291]

    # Menghitung jarak vertikal bibir
    jarak_vertikal = hitung_jarak(
        titik_atas,
        titik_bawah
    )

    # Menghitung jarak horizontal mulut
    jarak_horizontal = hitung_jarak(
        titik_kiri,
        titik_kanan
    )

    # Menghitung nilai MAR
    mar = jarak_vertikal / max(jarak_horizontal, 1e-6)

    return mar


# 8. FUNGSI DETEKSI POSISI KEPALA

# Fungsi menghitung posisi dan sudut kepala
def hitung_posisi_kepala(wajah, lebar_frame, tinggi_frame):

    # Mengambil titik-titik wajah yang diperlukan
    titik_wajah = [1, 152, 33, 263, 61, 291]

    # Mengubah koordinat landmark menjadi koordinat piksel
    titik_2d = []

    for indeks in titik_wajah:
        x = int(wajah[indeks].x * lebar_frame)
        y = int(wajah[indeks].y * tinggi_frame)
        titik_2d.append([x, y])

    # Model perkiraan bentuk wajah 3D
    titik_3d = [
        [0.0, 0.0, 0.0],
        [0.0, -330.0, -65.0],
        [-225.0, 170.0, -135.0],
        [225.0, 170.0, -135.0],
        [-150.0, -150.0, -125.0],
        [150.0, -150.0, -125.0]
    ]

    # Mengubah titik menjadi format NumPy
    titik_2d = np.array(titik_2d, dtype=np.float64)
    titik_3d = np.array(titik_3d, dtype=np.float64)

    # Memperkirakan parameter kamera
    focal_length = lebar_frame
    pusat_kamera = (lebar_frame / 2, tinggi_frame / 2)

    # Membuat matriks kamera
    matriks_kamera = np.array([
        [focal_length, 0, pusat_kamera[0]],
        [0, focal_length, pusat_kamera[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    # Mengatur distorsi kamera menjadi nol
    distorsi = np.zeros((4, 1))

    # Menghitung rotasi dan posisi kepala
    berhasil, rotasi, translasi = cv2.solvePnP(
        titik_3d,
        titik_2d,
        matriks_kamera,
        distorsi
    )

    # Memeriksa keberhasilan perhitungan
    if not berhasil:
        return (0.0, 0.0, 0.0)

    # Mengubah rotasi menjadi sudut
    matriks_rotasi, _ = cv2.Rodrigues(rotasi)
    sudut = cv2.RQDecomp3x3(matriks_rotasi)[0]

    # Mengembalikan hasil sudut kepala
    return sudut

# 9. SISTEM AUDIO PERINGATAN

# Mengatur interval bunyi alarm
interval_alarm = 10

# Menyimpan peringatan dengan prioritas tertinggi
peringatan_audio_aktif = None

# Mengatur keamanan akses audio
kunci_audio = threading.Lock()

# Menghentikan thread audio saat program selesai
audio_berhenti = threading.Event()


# Fungsi memperbarui peringatan yang aktif
def atur_peringatan_audio(peringatan):
    global peringatan_audio_aktif

    with kunci_audio:
        peringatan_audio_aktif = peringatan


# Fungsi menjalankan satu sistem alarm
def jalankan_audio():

    waktu_bunyi_terakhir = 0
    peringatan_sebelumnya = None

    while not audio_berhenti.is_set():

        # Mengambil peringatan aktif
        with kunci_audio:
            peringatan = peringatan_audio_aktif

        # Jika tidak ada peringatan
        if peringatan is None:
            peringatan_sebelumnya = None

        else:
            waktu_sekarang = time.time()

            # Bunyi jika peringatan berubah
            # atau interval alarm sudah tercapai
            if (
                peringatan != peringatan_sebelumnya
                or waktu_sekarang - waktu_bunyi_terakhir >= interval_alarm
            ):

                winsound.Beep(1000, 500)

                waktu_bunyi_terakhir = time.time()
                peringatan_sebelumnya = peringatan

        # Memeriksa kondisi kembali setiap 0,1 detik
        audio_berhenti.wait(0.1)


# Menjalankan satu thread audio
threading.Thread(
    target=jalankan_audio,
    daemon=True
).start()

# 10. INISIALISASI MEDIAPIPE

# Mengatur MediaPipe Face Landmarker
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

# Lokasi file model
model_path = "face_landmarker.task"

# Pengaturan deteksi wajah
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

# 10A. INISIALISASI MODEL YOLO
# Memuat model YOLO versi small
model_hp = YOLO("yolo26s.pt")

# 11. INISIALISASI WEBCAM

# Membuka webcam
kamera = cv2.VideoCapture(0)

# Memeriksa apakah webcam berhasil dibuka
if not kamera.isOpened():
    print("Webcam tidak dapat dibuka!")
    exit()

print("Deteksi wajah dimulai!")

# Menghitung waktu video
waktu_mulai = cv2.getTickCount()


# 12. PROSES DETEKSI WAJAH

# Menjalankan Face Landmarker
with FaceLandmarker.create_from_options(options) as landmarker:

    while True:

        # Mengambil gambar dari webcam
        berhasil, frame = kamera.read()

        if not berhasil:
            print("Gagal mengambil gambar!")
            break

        # Membalik gambar agar seperti cermin
        frame = cv2.flip(frame, 1)

        # Mengambil ukuran frame kamera
        tinggi_frame, lebar_frame = frame.shape[:2]

        # 12A. PROSES DETEKSI HP
        # Menjalankan deteksi setiap tiga frame
        if penghitung_frame % interval_deteksi_hp == 0:

            # Mendeteksi objek HP menggunakan YOLO
            hasil_deteksi_hp = model_hp.predict(
                frame,
                conf=confidence_hp,
                imgsz=ukuran_gambar_yolo,
                classes=[kelas_hp],
                verbose=False
            )[0]

            # Memeriksa apakah HP berhasil terdeteksi
            hp_terdeteksi = len(hasil_deteksi_hp.boxes) > 0

        # Menambah penghitung frame
        penghitung_frame += 1

        # Menggambar kotak deteksi HP
        if hasil_deteksi_hp is not None:

            for kotak_hp in hasil_deteksi_hp.boxes:

                # Mengambil koordinat kotak
                x1, y1, x2, y2 = (
                    kotak_hp.xyxy[0].cpu().numpy().astype(int)
                )

                # Mengambil nilai confidence
                nilai_confidence = float(kotak_hp.conf[0].item())

                # Menggambar kotak pada HP
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Menampilkan label HP
                cv2.putText(
                    frame,
                    f"HP: {nilai_confidence:.2f}",
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        # Mengubah format BGR menjadi RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Mengubah gambar menjadi format MediaPipe
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Menghitung waktu video dalam milidetik
        waktu = int(
            (cv2.getTickCount() - waktu_mulai)
            / cv2.getTickFrequency() * 1000
        )

        # Mendeteksi wajah
        hasil = landmarker.detect_for_video(
            mp_image,
            waktu
        )


        # 13. DETEKSI MATA, MULUT, DAN KEPALA

        if hasil.face_landmarks:

            for wajah in hasil.face_landmarks:

                # A. DETEKSI MATA

                # Titik landmark mata kanan
                mata_kanan = [33, 160, 158, 133, 153, 144]

                # Titik landmark mata kiri
                mata_kiri = [362, 385, 387, 263, 373, 380]

                # Menghitung EAR kedua mata
                ear_kanan = hitung_ear(wajah, mata_kanan)
                ear_kiri = hitung_ear(wajah, mata_kiri)

                # Menghitung rata-rata EAR
                ear_rata_rata = (ear_kanan + ear_kiri) / 2

                # Mendeteksi kondisi mata tertutup
                if ear_rata_rata < threshold_ear:

                    # Mencatat waktu awal mata tertutup
                    if waktu_mata_tertutup is None:
                        waktu_mata_tertutup = time.time()

                    # Menghitung durasi mata tertutup
                    durasi_tertutup = (
                        time.time() - waktu_mata_tertutup
                    )

                    # Memeriksa apakah terdeteksi kantuk
                    if durasi_tertutup >= batas_kantuk:

                        status_mata = "TERDETEKSI KANTUK"
                        warna_status = (0, 0, 255)

                        if durasi_tertutup >= batas_kantuk:

                            status_mata = "TERDETEKSI KANTUK"
                            warna_status = (0, 0, 255)

                        else:
                            status_mata = "MATA TERTUTUP"
                            warna_status = (0, 165, 255)

                    else:
                        status_mata = "MATA TERTUTUP"
                        warna_status = (0, 165, 255)

                else:
                    # Mengatur ulang waktu mata tertutup
                    waktu_mata_tertutup = None
                    waktu_alarm_terakhir = None

                    status_mata = "MATA TERBUKA"
                    warna_status = (0, 255, 0)

                # DETEKSI WAKTU TIDAK BERKEDIP
                if ear_rata_rata < threshold_ear:
                    # Menandai bahwa mata sedang tertutup
                    mata_sebelumnya_tertutup = True

                else:
                    # Memeriksa apakah mata baru saja selesai berkedip
                    if mata_sebelumnya_tertutup:
                        waktu_terakhir_berkedip = time.time()
                        peringatan_tidak_berkedip = False

                    # Menandai bahwa mata sudah terbuka kembali
                    mata_sebelumnya_tertutup = False

                # Menghitung durasi sejak kedipan terakhir
                durasi_tidak_berkedip = (
                    time.time() - waktu_terakhir_berkedip
                )

                # Memeriksa batas waktu tidak berkedip
                if durasi_tidak_berkedip >= batas_tidak_berkedip:
                    peringatan_tidak_berkedip = True

                # B. DETEKSI MULUT

                # Menghitung nilai MAR
                mar = hitung_mar(wajah)

                # Memeriksa apakah mulut terbuka lebar
                if mar > threshold_mar:

                    # Mencatat waktu awal mulut terbuka
                    if waktu_mulut_terbuka is None:
                        waktu_mulut_terbuka = time.time()

                    # Menghitung durasi mulut terbuka
                    durasi_mulut_terbuka = (
                        time.time() - waktu_mulut_terbuka
                    )

                    # Menandai kondisi menguap
                    if durasi_mulut_terbuka >= batas_menguap:
                        sedang_menguap = True

                else:

                    # Menghitung satu kejadian menguap
                    if sedang_menguap:
                        jumlah_menguap += 1

                        # Memberikan peringatan setelah dua kali menguap
                        if jumlah_menguap >= 2:
                            waktu_peringatan_menguap = time.time()

                    # Mengatur ulang kondisi mulut
                    sedang_menguap = False
                    waktu_mulut_terbuka = None


               # C. DETEKSI KEPALA

                # Menghitung sudut posisi kepala
                sudut_kepala = hitung_posisi_kepala(
                    wajah,
                    lebar_frame,
                    tinggi_frame
                )

                # Mengambil nilai sudut menoleh (yaw)
                yaw = sudut_kepala[1]

                # Mengambil nilai sudut kepala menunduk (pitch)
                pitch = sudut_kepala[0]

                # PROSES KALIBRASI DAN DETEKSI KEPALA MENUNDUK

                # Memeriksa apakah kalibrasi sudah selesai
                if not kalibrasi_pitch_selesai:

                    # Mengumpulkan nilai Pitch saat kepala tegak
                    data_pitch_normal.append(pitch)

                    # Memeriksa apakah jumlah sampel sudah cukup
                    if len(data_pitch_normal) >= jumlah_sampel_kalibrasi:

                        # Menghitung rata-rata sudut menggunakan metode lingkaran
                        rata_sin = sum(
                            math.sin(math.radians(nilai))
                            for nilai in data_pitch_normal
                        ) / len(data_pitch_normal)

                        rata_cos = sum(
                            math.cos(math.radians(nilai))
                            for nilai in data_pitch_normal
                        ) / len(data_pitch_normal)

                        # Menentukan nilai Pitch normal
                        pitch_normal = math.degrees(
                            math.atan2(rata_sin, rata_cos)
                        )

                        # Menandai kalibrasi selesai
                        kalibrasi_pitch_selesai = True

                        print("Kalibrasi Pitch selesai!")
                        print(f"Pitch normal: {pitch_normal:.2f}")

                else:

                    # Menghitung perubahan sudut dari posisi normal
                    selisih_pitch = (
                        (pitch - pitch_normal + 180) % 360
                    ) - 180

                    # Memeriksa apakah kepala menunduk
                    if selisih_pitch > threshold_pitch_delta:

                        # Mencatat waktu awal kepala menunduk
                        if waktu_mulai_menunduk is None:
                            waktu_mulai_menunduk = time.time()

                        # Menghitung durasi kepala menunduk
                        durasi_menunduk = (
                            time.time() - waktu_mulai_menunduk
                        )

                        # Memeriksa batas durasi kepala menunduk
                        if (
                            durasi_menunduk >= batas_menunduk
                            and not sedang_menunduk
                        ):

                            # Menandai kondisi kepala sedang menunduk
                            sedang_menunduk = True

                            # Menghitung kejadian kepala menunduk
                            jumlah_kepala_menunduk += 1

                    else:

                        # Mengatur ulang kondisi kepala
                        waktu_mulai_menunduk = None
                        sedang_menunduk = False

                # Memeriksa apakah kepala menoleh
                if abs(yaw) > threshold_yaw:

                    # Mencatat waktu awal kepala menoleh
                    if waktu_mulai_menoleh is None:
                        waktu_mulai_menoleh = time.time()

                    # Menghitung durasi kepala menoleh
                    durasi_menoleh = time.time() - waktu_mulai_menoleh

                    # Memeriksa apakah batas durasi telah tercapai
                    if (
                        durasi_menoleh >= batas_menoleh
                        and not sedang_menoleh
                    ):

                        # Menandai kondisi kurang fokus
                        sedang_menoleh = True

                        # Menambah jumlah kejadian kurang fokus
                        jumlah_kurang_fokus += 1

                        # Menyimpan waktu peringatan
                        waktu_peringatan_fokus = time.time()

                else:

                    # Mengatur ulang kondisi kepala
                    waktu_mulai_menoleh = None
                    sedang_menoleh = False
                    waktu_peringatan_fokus = None


                # 14. MENGGAMBAR LANDMARK WAJAH
                # Menggambar semua titik wajah
                for titik in wajah:

                    x = int(titik.x * lebar_frame)
                    y = int(titik.y * tinggi_frame)

                    cv2.circle(
                        frame,
                        (x, y),
                        1,
                        (0, 255, 0),
                        -1
                    )

                # Menandai titik mata kanan dengan warna biru
                for indeks in mata_kanan:

                    x = int(wajah[indeks].x * lebar_frame)
                    y = int(wajah[indeks].y * tinggi_frame)

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (255, 0, 0),
                        -1
                    )

                # Menandai titik mata kiri dengan warna merah
                for indeks in mata_kiri:

                    x = int(wajah[indeks].x * lebar_frame)
                    y = int(wajah[indeks].y * tinggi_frame)

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 0, 255),
                        -1
                    )


                # 15. DASHBOARD MONITORING

                # Menampilkan status mata
                cv2.putText(
                    frame,
                    f"Status Mata: {status_mata}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    warna_status,
                    2
                )

                # Menampilkan nilai EAR
                cv2.putText(
                    frame,
                    f"EAR Kanan: {ear_kanan:.3f}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"EAR Kiri: {ear_kiri:.3f}",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                # Menampilkan informasi menguap
                cv2.putText(
                    frame,
                    f"MAR: {mar:.3f} | Menguap: {jumlah_menguap}",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

                # Menampilkan informasi kepala
                cv2.putText(
                    frame,
                    f"Yaw: {yaw:.2f} | Pitch: {pitch:.2f}",
                    (20, 175),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                # Menampilkan jumlah kurang fokus
                cv2.putText(
                    frame,
                    f"Kurang Fokus: {jumlah_kurang_fokus}",
                    (20, 210),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2
                )

                # Menampilkan jumlah kepala menunduk
                cv2.putText(
                    frame,
                    f"Kepala Menunduk: {jumlah_kepala_menunduk}",
                    (20, 245),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2
                )

                # Menampilkan status deteksi HP
                status_hp = (
                    "HP TERDETEKSI"
                    if hp_terdeteksi
                    else "HP BELUM TERDETEKSI"
                )

                warna_hp = (
                    (0, 0, 255)
                    if hp_terdeteksi
                    else (0, 255, 0)
                )

                cv2.putText(
                    frame,
                    status_hp,
                    (20, 280),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    warna_hp,
                    2
                )

                # Menampilkan durasi tidak berkedip
                cv2.putText(
                    frame,
                    f"Tidak Berkedip: {durasi_tidak_berkedip:.1f}s",
                    (20, 315),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )


                # 16. MENAMPILKAN PERINGATAN

                # Peringatan sering menguap
                if waktu_peringatan_menguap is not None:
                    selisih_waktu = (
                        time.time() - waktu_peringatan_menguap
                    )

                    if selisih_waktu <= durasi_peringatan_menguap:
                        cv2.putText(
                            frame,
                            "PERINGATAN: SERING MENGUAP!",
                            (20, 350),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 0, 255),
                            2
                        )

                # Peringatan kurang fokus
                if sedang_menoleh:
                    cv2.putText(
                        frame,
                        "PERINGATAN: KURANG FOKUS!",
                        (20, 380),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                # Peringatan kepala menunduk
                if sedang_menunduk:
                    cv2.putText(
                        frame,
                        "PERINGATAN: KEPALA MENUNDUK!",
                        (20, 410),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                # Peringatan tidak berkedip
                if peringatan_tidak_berkedip:
                    cv2.putText(
                        frame,
                        "PERINGATAN: TIDAK BERKEDIP!",
                        (20, 440),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )


        # 17. KONDISI WAJAH TIDAK TERDETEKSI

        else:

            # Mengatur ulang penghitung durasi mata
            waktu_mata_tertutup = None
            waktu_alarm_terakhir = None

            # Mengatur ulang penghitung durasi mulut
            waktu_mulut_terbuka = None
            sedang_menguap = False

            # Mengatur ulang penghitung durasi kepala
            waktu_mulai_menoleh = None
            sedang_menoleh = False

            # Menampilkan informasi wajah tidak terdeteksi
            cv2.putText(
                frame,
                "WAJAH TIDAK TERDETEKSI",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        # 18A. MENAMPILKAN STATUS DETEKSI HP
        # Memeriksa status keberadaan HP
        if hp_terdeteksi:

            status_hp = "HP TERDETEKSI!"
            warna_hp = (0, 0, 255)

        else:

            status_hp = "HP BELUM TERDETEKSI"
            warna_hp = (0, 255, 0)

        # 18B. SISTEM PRIORITAS AUDIO

        # Menentukan peringatan dengan prioritas tertinggi
        peringatan_prioritas = None

        if hasil.face_landmarks:

            # Prioritas 1: Kantuk
            if status_mata == "TERDETEKSI KANTUK":
                peringatan_prioritas = "kantuk"

            # Prioritas 2: HP terdeteksi
            elif hp_terdeteksi:
                peringatan_prioritas = "hp"

            # Prioritas 3: Kepala menunduk
            elif sedang_menunduk:
                peringatan_prioritas = "menunduk"

            # Prioritas 4: Kurang fokus karena menoleh
            elif sedang_menoleh:
                peringatan_prioritas = "menoleh"

            # Prioritas 5: Tidak berkedip
            elif peringatan_tidak_berkedip:
                peringatan_prioritas = "tidak_berkedip"

            # Prioritas 6: Sering menguap
            elif (
                waktu_peringatan_menguap is not None
                and time.time() - waktu_peringatan_menguap
                <= durasi_peringatan_menguap
            ):
                peringatan_prioritas = "menguap"

        # Mengirim peringatan ke sistem audio
        atur_peringatan_audio(peringatan_prioritas)

        # 18. MENAMPILKAN HASIL WEBCAM

        # Menampilkan hasil deteksi
        cv2.imshow("Deteksi Kantuk dan Kurang Fokus", frame)

        # Tekan Q untuk keluar dari program
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# 19. MENUTUP WEBCAM

audio_berhenti.set()

kamera.release()
cv2.destroyAllWindows()