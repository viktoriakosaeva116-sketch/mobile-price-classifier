# 📱 Mobile Price Classifier

Прогноз ценового диапазона смартфона (0–3) на основе технических характеристик с веб-приложением на Streamlit.

- **0** — низкий  
- **1** — средний  
- **2** — высокий  
- **3** — очень высокий  

## 📦 Файлы
- `app.py` — веб-приложение с русским интерфейсом
- `train_model.py` — обучение и сравнение моделей
- `best_model.pkl` — готовая модель (создаётся автоматически)
- `requirements.txt` — зависимости

## 📥 Данные
Исходные данные: [Mobile Price Classification (Kaggle)](https://www.kaggle.Com/datasets/iabhishekofficial/mobile-price-classification)  
Скачайте `train.csv` и поместите в папку проекта перед запуском.

## ▶️ Запуск
1. Установите зависимости:
   ```bash
   pip install -r requirements.txt