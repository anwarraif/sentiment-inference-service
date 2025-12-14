# File for preprocess
# File ini berisi seluruh logic preprocessing teks sebelum masuk ke model

import re
# re → digunakan untuk regular expression (membersihkan karakter non-huruf)
from nltk.corpus import stopwords
# stopwords → daftar kata umum (the, is, and, dll) yang akan dihapus
from nltk.stem.porter import PorterStemmer
# PorterStemmer → algoritma stemming untuk mengubah kata ke bentuk dasarnya
import nltk
# nltk → library NLP utama yang menyediakan stopwords dan stemmer
import pickle
# pickle → digunakan untuk load vectorizer yang sudah disimpan sebelumnya
from scipy.sparse import csr_matrix
# csr_matrix → format sparse matrix hasil transformasi vectorizer


nltk.download('stopwords')
# memastikan resource stopwords tersedia (akan di-download jika belum ada)


class Preprocess:
    """
    Preprocessing Data
    Kelas ini bertanggung jawab untuk:
    - membersihkan teks
    - melakukan stemming
    - mengubah teks menjadi representasi numerik menggunakan vectorizer
    """
    def __init__(self, vectorizer_path: str='assets/vectorizer.pickle') -> None:
        # load vectorizer (misalnya TF-IDF / CountVectorizer) dari file pickle
        self.vectorizer = pickle.load(open(vectorizer_path, 'rb'))

        # inisialisasi Porter Stemmer
        self.port_stem = PorterStemmer()

    def __run_stemming(self, content: str) -> str:
        # menghapus semua karakter selain huruf (angka & simbol dibuang)
        stemmed_content = re.sub('[^a-zA-Z]', " ", content)

        # mengubah seluruh teks menjadi huruf kecil
        stemmed_content = stemmed_content.lower()

        # memecah kalimat menjadi list kata
        stemmed_content = stemmed_content.split()

        # melakukan:
        # - filtering stopwords
        # - stemming setiap kata yang lolos filter
        stemmed_content = [
            self.port_stem.stem(word)
            for word in stemmed_content
            if word not in stopwords.words('english')
        ]

        # menggabungkan kembali list kata menjadi satu string
        stemmed_content = " ".join(stemmed_content)

        # mengembalikan teks yang sudah dibersihkan & distemming
        return stemmed_content

    def run_preprocess(self, text: str) -> csr_matrix:
        # menjalankan proses stemming & cleaning
        stemmed_text = self.__run_stemming(content=text)

        # mengubah teks menjadi vector numerik menggunakan vectorizer
        # hasilnya berupa sparse matrix (csr_matrix)
        return self.vectorizer.transform([stemmed_text])


if __name__ == '__main__':
    # contoh penggunaan class Preprocess
    preprocess = Preprocess()

    # menjalankan preprocessing pada contoh kalimat
    print(preprocess.run_preprocess('that food is so good'))

    # mengecek tipe output (harus csr_matrix)
    print(type(preprocess.run_preprocess('that food is so good')))
