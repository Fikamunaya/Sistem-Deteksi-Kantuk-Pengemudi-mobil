# 1. IMPORT LIBRARY
import cv2
import mediapipe as mp
import numpy as np
import math
import time
import winsound
import threading

# 2. VARIABEL DETEKSI MATA
# Batas nilai EAR untuk mendeteksi mata tertutup
threshold_ear = 0.20

# Menyimpan waktu ketika mata mulai tertutup
waktu_mata_tertutup = None

# Batas durasi mata tertutup untuk mendeteksi kantuk
batas_kantuk = 2

# Mengatur waktu dan interval alarm kantuk
waktu_alarm_terakhir = None
interval_alarm = 10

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
batas_menoleh = 2.0

# Menyimpan waktu ketika kepala mulai menoleh
waktu_mulai_menoleh = None

# Menandai kondisi kepala sedang menoleh
sedang_menoleh = False

# Menghitung jumlah kejadian kurang fokus
jumlah_kurang_fokus = 0

# Mengatur waktu dan durasi peringatan kurang fokus
waktu_peringatan_fokus = None
durasi_peringatan_fokus = 3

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

# 9. FUNGSI ALARM

# Fungsi membunyikan alarm tiga kali
def bunyikan_alarm():

    for i in range(3):
        winsound.Beep(1000, 500)
        time.sleep(0.2)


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

                        # Mengatur waktu alarm
                        waktu_sekarang = time.time()

                        # Memeriksa interval alarm
                        if (
                            waktu_alarm_terakhir is None
                            or waktu_sekarang - waktu_alarm_terakhir
                            >= interval_alarm
                        ):

                            waktu_alarm_terakhir = waktu_sekarang

                            # Menjalankan alarm menggunakan thread
                            threading.Thread(
                                target=bunyikan_alarm,
                                daemon=True
                            ).start()

                    else:
                        status_mata = "MATA TERTUTUP"
                        warna_status = (0, 165, 255)

                else:
                    # Mengatur ulang waktu mata tertutup
                    waktu_mata_tertutup = None
                    waktu_alarm_terakhir = None

                    status_mata = "MATA TERBUKA"
                    warna_status = (0, 255, 0)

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

                # Memeriksa apakah kepala menoleh
                if abs(yaw) > threshold_yaw:

                    # Mencatat waktu awal kepala menoleh
                    if waktu_mulai_menoleh is None:
                        waktu_mulai_menoleh = time.time()

                    # Menghitung durasi kepala menoleh
                    durasi_menoleh = (
                        time.time() - waktu_mulai_menoleh
                    )

                    # Menghitung satu kejadian kurang fokus
                    if (
                        durasi_menoleh >= batas_menoleh
                        and not sedang_menoleh
                    ):

                        sedang_menoleh = True
                        jumlah_kurang_fokus += 1

                        # Menyimpan waktu peringatan
                        waktu_peringatan_fokus = time.time()

                else:

                    # Mengatur ulang kondisi kepala
                    waktu_mulai_menoleh = None
                    sedang_menoleh = False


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


                # 15. MENAMPILKAN HASIL DETEKSI

                # Menampilkan status mata
                cv2.putText(
                    frame,
                    status_mata,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    warna_status,
                    2
                )

                # Menampilkan nilai EAR kanan
                cv2.putText(
                    frame,
                    f"EAR Kanan: {ear_kanan:.3f}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                # Menampilkan nilai EAR kiri
                cv2.putText(
                    frame,
                    f"EAR Kiri: {ear_kiri:.3f}",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                # Menampilkan nilai MAR
                cv2.putText(
                    frame,
                    f"MAR: {mar:.3f}",
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                # Menampilkan jumlah menguap
                cv2.putText(
                    frame,
                    f"Jumlah Menguap: {jumlah_menguap}",
                    (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # Menampilkan sudut kepala
                cv2.putText(
                    frame,
                    f"Yaw: {yaw:.2f}",
                    (20, 220),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                # Menampilkan jumlah kejadian kurang fokus
                cv2.putText(
                    frame,
                    f"Kurang Fokus: {jumlah_kurang_fokus}",
                    (20, 250),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2
                )


                # 16. MENAMPILKAN PERINGATAN

                # Memeriksa waktu peringatan menguap
                if waktu_peringatan_menguap is not None:

                    selisih_waktu = (
                        time.time() - waktu_peringatan_menguap
                    )

                    # Menampilkan peringatan menguap selama 3 detik
                    if selisih_waktu <= durasi_peringatan_menguap:

                        cv2.putText(
                            frame,
                            "PERINGATAN: SERING MENGUAP!",
                            (20, 300),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )

                # Memeriksa waktu peringatan kurang fokus
                if waktu_peringatan_fokus is not None:

                    selisih_waktu = (
                        time.time() - waktu_peringatan_fokus
                    )

                    # Menampilkan peringatan kurang fokus selama 3 detik
                    if selisih_waktu <= durasi_peringatan_fokus:

                        cv2.putText(
                            frame,
                            "PERINGATAN: KURANG FOKUS!",
                            (20, 330),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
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


        # 18. MENAMPILKAN HASIL WEBCAM

        # Menampilkan hasil deteksi
        cv2.imshow("Deteksi Kantuk dan Kurang Fokus", frame)

        # Tekan Q untuk keluar dari program
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# 19. MENUTUP WEBCAM

# Melepaskan kamera
kamera.release()

# Menutup seluruh jendela OpenCV
cv2.destroyAllWindows()