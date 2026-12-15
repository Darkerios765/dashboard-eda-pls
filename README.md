# Dashboard EDA – PLS Regression

## Isi repository
- `app.py`: aplikasi Streamlit.
- `requirements.txt`: daftar library Python.
- `data_cleaned.csv`: hanya variabel model Q1–Q10 dan Q15.

Dataset di paket ini sudah dipisahkan dari kolom identitas seperti timestamp, email, NIM, nama, fakultas, program studi, jenis kelamin, dan nomor WhatsApp.

## Cara deploy ke Streamlit Community Cloud
1. Ekstrak ZIP ini.
2. Buat repository GitHub baru bernama `dashboard-eda-pls`. Pilih **Public** jika aplikasi ingin dapat dibuka siapa saja.
3. Upload ketiga file di atas ke root repository (jangan masukkan ke subfolder).
4. Buka https://share.streamlit.io/ lalu masuk menggunakan GitHub dan izinkan akses repository.
5. Klik **Create app** → **Yup, I have an app**.
6. Pilih repository `dashboard-eda-pls`, branch `main`, dan file path `app.py`.
7. Opsional: tentukan subdomain aplikasi, lalu klik **Deploy**.
8. Setelah deployment selesai, Streamlit memberikan URL berakhiran `.streamlit.app` yang dapat dibagikan.

## Memperbarui aplikasi
Edit file di GitHub dan commit perubahan. Streamlit Community Cloud akan mendeteksi perubahan pada repository dan memperbarui aplikasi.

## Catatan privasi
Aplikasi menyediakan pratinjau dan unduhan data analisis berisi Q1–Q10 dan Q15. Pastikan data ini memang boleh dibagikan kepada publik sebelum menjadikan aplikasi public. Jangan unggah dataset mentah yang memuat nama, email, NIM, atau nomor telepon.
