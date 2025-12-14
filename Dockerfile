FROM python:3.8
# Menggunakan base image Python versi 3.8 sebagai environment runtime

WORKDIR /app
# Menetapkan direktori kerja di dalam container ke /app

ADD requirements.txt /app/
# Menyalin file requirements.txt ke dalam container (folder /app)

ADD . /app/
# Menyalin seluruh source code dan asset project ke dalam container

RUN pip install -r requirements.txt
# Menginstall seluruh dependency Python yang didefinisikan di requirements.txt

ENV MODEL_PATH="/app/assets/Logistic Regression_v1.0.0.joblib"
# Environment variable untuk path model ML yang akan digunakan saat inference

ENV VECTORIZER_PATH="/app/assets/vectorizer.pickle"
# Environment variable untuk path vectorizer preprocessing

ENV UNCERTAINTY_THRESHOLD=0.6
# Threshold untuk menentukan apakah prediksi dianggap tidak pasti (uncertain)

CMD [ "python", "app.py"]
# Command default yang dijalankan saat container start
# Menjalankan aplikasi utama (app.py)
