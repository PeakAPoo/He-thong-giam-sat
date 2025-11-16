## Bước 1 — Cài module venv nếu chưa có

sudo apt install python3-venv -y

## Bước 2 — Tạo môi trường ảo trong thư mục dự án

cd ~/he_thong_giam_sat
python3 -m venv venv

## Bước 3 — Kích hoạt môi trường ảo

source venv/bin/activate

Khi kích hoạt thành công sẽ thấy terminal chuyển thành:
(venv) kali@kali:~/he_thong_giam_sat$

## Bước 4 — Cài yêu cầu từ requirements.txt

pip install -r requirements.txt

## Bước 5 — Chạy hệ thống của bạn

streamlit run main.py

# 🧽 3. Tắt môi trường ảo khi không dùng nữa

deactivate


"# He-thong-giam-sat" 
