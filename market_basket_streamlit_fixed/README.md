# Market Basket Analysis Streamlit App - Bản đã sửa lỗi chạy

## Điểm đã sửa
- Đã kèm sẵn file trong models/ nên app chạy ngay
- Không còn phụ thuộc mlxtend để tránh lỗi cài thư viện
- Vẫn đủ 3 trang, cache, models/, app.py, requirements.txt

## Cách chạy
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Nếu muốn tạo lại model artifacts, chạy thêm:
```bash
python prepare_model.py
```
