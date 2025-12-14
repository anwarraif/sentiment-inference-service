# File for Inference Model
# File ini digunakan untuk melakukan inference / prediksi menggunakan model ML yang sudah dilatih

from joblib import load
# load → digunakan untuk memuat model machine learning yang disimpan dengan joblib

from preprocess import Preprocess
# Preprocess → class preprocessing teks (cleaning, stemming, vectorization)

from scipy.sparse import csr_matrix
# csr_matrix → tipe data input model hasil vectorizer

import os
# os → digunakan untuk membaca environment variable (MODEL_PATH, dll)

import numpy as np
# numpy → digunakan untuk operasi numerik dan array probabilitas


class InferenceModel(object):
    def __init__(self,
                model_path: str = os.getenv(
                    "MODEL_PATH",
                    "assets/Logistic Regression_v1.0.0.joblib"
                ),  # path model diambil dari env, fallback ke default jika kosong
                vectorizer_path: str = os.getenv(
                    "VECTORIZER_PATH",
                    'assets/vectorizer.pickle'
                ),  # path vectorizer untuk preprocessing
                classes: list = ['negative', 'positive']
                ) -> None:
            # Load your model
        self.model = load(model_path)
        # model → classifier yang sudah dilatih (Logistic Regression)

        self.classes = classes
        # classes → mapping index probabilitas ke label kelas

        self.preprocess_class: Preprocess = Preprocess(
            vectorizer_path=vectorizer_path
        )
        # inisialisasi preprocessing pipeline

        # Threshold uncertainty
        self.uncertainty_threshold = float(
            os.getenv("UNCERTAINTY_THRESHOLD", 0.6)
        )
        # threshold untuk menentukan apakah prediksi dianggap tidak yakin

    
    def preprocess(self, text: str) -> csr_matrix:
        # menjalankan preprocessing teks hingga menjadi vector numerik
        return self.preprocess_class.run_preprocess(text=text)
    
    def postprocess(self, probs: np.array):
        # post-processing hasil probabilitas model
        # output: Label, Confidence, Uncertainty Score, dan flag uncertainty

        # contoh probs: [0.95, 0.05]
        pred_index = probs.argmax()
        # mengambil index probabilitas terbesar

        prediction = self.classes[pred_index]
        # mapping index ke label kelas

        conf = probs[pred_index]
        # confidence score dari prediksi utama

        # Implement Monitoring Performance untuk Setiap inputan yang ada
        ## Uncertainty Sampling -> Uncertainty Score
        is_uncertain, uncertainty_score = self.uncertainty_detection(probs)
        # menghitung apakah prediksi termasuk tidak pasti

        return prediction, conf, is_uncertain, uncertainty_score
    
    def uncertainty_detection(self, probs: np.array):
        """
        Uncertainty Detection using Margin Of Confidence
        """
        probs = probs.tolist()
        # mengubah numpy array menjadi list python

        probs = sorted(probs, reverse=True)
        # mengurutkan probabilitas dari terbesar ke terkecil

        print(probs)
        # debugging untuk melihat distribusi probabilitas

        most_conf = probs[0]
        # probabilitas tertinggi

        next_most_conf = probs[1]
        # probabilitas tertinggi kedua

        uncertainty_score = float(1 - (most_conf - next_most_conf))
        # semakin kecil margin confidence, semakin tinggi uncertainty

        is_uncertain = 1 if uncertainty_score > self.uncertainty_threshold else 0
        # menentukan apakah prediksi dianggap uncertain

        return is_uncertain, uncertainty_score
    
    def predict(self, text: str) -> dict:
        # pipeline inference end-to-end

        preprocessed_text = self.preprocess(text=text)
        # preprocessing input teks

        probs = self.model.predict_proba(preprocessed_text)[0]
        # mengambil probabilitas prediksi dari model
        # [[0.95, 0.05]] -> [0.95, 0.05]

        prediction, conf, is_uncertain, uncertainty_score = self.postprocess(
            probs=probs
        )
        # post-processing hasil model

        return {
            "text": text,
            # teks input asli

            "prediction": prediction,
            # label hasil prediksi

            "confidence": float(conf),
            # confidence score prediksi

            "is_uncertain": is_uncertain,
            # flag apakah prediksi dianggap tidak yakin

            "uncertainty_score": uncertainty_score
            # nilai uncertainty untuk monitoring
        }
