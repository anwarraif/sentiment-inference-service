# File for Code App Service using FastAPI.
# File ini berfungsi sebagai service API untuk inference model menggunakan FastAPI

from fastapi import FastAPI
# FastAPI → framework untuk membuat REST API yang cepat dan ringan

from model import InferenceModel
# InferenceModel → class yang menangani preprocessing, inference, dan postprocessing

from datetime import datetime
# datetime → digunakan untuk menambahkan timestamp pada hasil prediksi


app = FastAPI()
# inisialisasi aplikasi FastAPI

model = InferenceModel()
# inisialisasi model inference saat aplikasi dijalankan


@app.get("/")
async def predict(text: str):
    # endpoint GET untuk melakukan prediksi berbasis query parameter

    result_predict = model.predict(text=text)
    # menjalankan inference model pada input teks

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    # membuat timestamp waktu prediksi

    result_predict["timestamp"] = timestamp
    # menambahkan timestamp ke response hasil prediksi

    return result_predict
    # mengembalikan hasil prediksi dalam format JSON


# Perlu pake post method construct input json -> {"text": ""}
# Komentar ini menunjukkan rencana pengembangan endpoint POST dengan body JSON
# /predict/text → contoh path endpoint yang diusulkan


if __name__ == "__main__":
    # entry point ketika file dijalankan langsung

    import uvicorn
    # uvicorn → ASGI server untuk menjalankan aplikasi FastAPI

    uvicorn.run(app, host="0.0.0.0", port=8000)
    # menjalankan server FastAPI pada semua interface di port 8000
