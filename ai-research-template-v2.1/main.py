import uvicorn
from fastapi import FastAPI
from app.Kernel import app
from config.middleware import setup_middleware
from config.routes import setup_routes
from config.exception import setup_exception


"""Pada bagian ini terdapat Setup Middleware, Exception Handler, dan Routes untuk 
aplikasi FastAPI.
1. setup_middleware(app): Fungsi ini digunakan untuk mengatur middleware 
yang akan digunakan dalam aplikasi. Middleware adalah komponen yang dapat 
memproses permintaan dan respons. Fungsi ini akan menambahkan middleware 
yang diperlukan untuk aplikasi, seperti CORS, logging, atau middleware lainnya sesuai kebutuhan dengan tujuan 
meningkatkan keamanan aplikasi.
2. setup_exception(app): Fungsi ini digunakan untuk mengatur penanganan exception 
atau error dalam aplikasi. Dengan menggunakan fungsi ini, Anda dapat menangani 
berbagai jenis error yang mungkin terjadi selama eksekusi aplikasi, seperti 
error 404, error 500, atau error khusus lainnya. 
3. setup_routes(app): Fungsi ini digunakan untuk mengatur rute atau endpoint dalam aplikasi. 
Rute adalah URL yang dapat diakses oleh pengguna untuk berinteraksi dengan aplikasi. 
Fungsi ini akan menambahkan rute yang diperlukan untuk aplikasi, seperti rute untuk API, rute untuk halaman
contoh nya rute untuk chatbot, atau rute lainnya sesuai kebutuhan dengan tujuan.
"""

setup_middleware(app)
setup_exception(app)
setup_routes(app)
# appv2=FastAPI()
# from routes.api.v1 import router as v1_router
# app.include_router(v1_router, prefix="/api/v1", tags=["chatbot"])

if __name__ == "__main__":
    uvicorn.run("main:app",
            host="localhost",
            port=8002,
            reload=True
            )
