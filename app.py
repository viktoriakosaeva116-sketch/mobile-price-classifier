import streamlit as st
import pandas as pd
import joblib
import numpy as np

@st.cache_resource
def load_model():
    return joblib.load('best_model.pkl')

model = load_model()

FEATURE_NAMES = [
    "battery_power", "blue", "clock_speed", "dual_sim", "fc", "four_g",
    "int_memory", "m_dep", "mobile_wt", "n_cores", "pc", "px_height",
    "px_width", "ram", "sc_h", "sc_w", "talk_time", "three_g",
    "touch_screen", "wifi"
]

RU_NAMES = {
    "battery_power": "Ёмкость аккумулятора (мА·ч)",
    "blue": "Bluetooth",
    "clock_speed": "Тактовая частота процессора (ГГц)",
    "dual_sim": "Поддержка двух SIM-карт",
    "fc": "Фронтальная камера (Мпикс)",
    "four_g": "Поддержка 4G",
    "int_memory": "Внутренняя память (ГБ)",
    "m_dep": "Толщина (см)",
    "mobile_wt": "Вес (гр)",
    "n_cores": "Количество ядер процессора",
    "pc": "Основная камера (Мпикс)",
    "px_height": "Высота экрана (пикс)",
    "px_width": "Ширина экрана (пикс)",
    "ram": "Оперативная память (МБ)",
    "sc_h": "Высота экрана (см)",
    "sc_w": "Ширина экрана (см)",
    "talk_time": "Время разговора (часы)",
    "three_g": "Поддержка 3G",
    "touch_screen": "Сенсорный экран",
    "wifi": "Wi-Fi"
}

st.set_page_config(page_title="📱 Классификатор ценового диапазона", layout="wide")
st.title("📱 Классификатор ценового диапазона смартфонов")
st.markdown("""
Это приложение предсказывает, к какому из **4 ценовых диапазонов** относится смартфон:
- **0** — низкий  
- **1** — средний  
- **2** — высокий  
- **3** — очень высокий  
""")

st.sidebar.header("📤 Ввод данных")
option = st.sidebar.radio("Выберите способ ввода:", ("Вручную", "Загрузить CSV"))

if option == "Вручную":
    st.subheader("✏️ Введите характеристики смартфона")
    col1, col2 = st.columns(2)
    inputs = {}
    for i, feat in enumerate(FEATURE_NAMES):
        ru_label = RU_NAMES[feat]
        with col1 if i % 2 == 0 else col2:
            if feat in ["blue", "dual_sim", "four_g", "three_g", "touch_screen", "wifi"]:
                val = st.selectbox(ru_label, ["Нет", "Да"], key=feat)
                inputs[feat] = 1 if val == "Да" else 0
            else:
                kwargs = {"value": 0, "key": feat}
                if feat == "clock_speed":
                    kwargs.update({"min_value": 0.0, "max_value": 5.0, "step": 0.1})
                elif feat == "m_dep":
                    kwargs.update({"min_value": 0.1, "max_value": 1.0, "step": 0.1})
                elif feat == "sc_w":
                    kwargs.update({"min_value": 1, "max_value": 100})
                elif feat == "ram":
                    kwargs.update({"min_value": 0, "max_value": 8000})
                elif feat == "battery_power":
                    kwargs.update({"min_value": 500, "max_value": 20000})
                elif feat in ["px_height", "px_width"]:
                    kwargs.update({"min_value": 0, "max_value": 2000})
                else:
                    kwargs.update({"min_value": 0, "max_value": 10000})
                if feat in ["clock_speed", "m_dep"]:
                    inputs[feat] = st.number_input(ru_label, **kwargs)
                else:
                    inputs[feat] = st.number_input(ru_label, **{k: int(v) if isinstance(v, float) else v for k, v in kwargs.items()})
    
    if st.button("🔍 Предсказать"):
        input_vec = np.array([[inputs[f] for f in FEATURE_NAMES]])
        pred = model.predict(input_vec)[0]
        range_labels = {0: "низкий", 1: "средний", 2: "высокий", 3: "очень высокий"}
        st.success(f"✅ Предсказанный ценовой диапазон: **{pred}** — **{range_labels[pred]}**")
        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(input_vec)[0]
            prob_df = pd.DataFrame({
                "Диапазон": [f"{i} ({range_labels[i]})" for i in range(4)],
                "Вероятность": probas
            })
            st.bar_chart(prob_df.set_index("Диапазон"))

else:
    st.subheader("📤 Загрузите CSV-файл с характеристиками")
    st.info("Файл должен содержать **20 признаков**, как в обучающих данных (без 'price_range').")
    uploaded_file = st.file_uploader("Выберите CSV-файл", type=["csv"])
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            
            # 🔧 Автоматически удаляем 'id', если он есть
            if 'id' in df.columns:
                df = df.drop('id', axis=1)
            
            st.write("Предварительный просмотр (первые 5 строк):")
            st.dataframe(df.head())
            
            if st.button("🚀 Выполнить предсказание"):
                if df.shape[1] != 20:
                    st.error(f"Ожидалось 20 признаков, но получено {df.shape[1]}. Убедитесь, что в файле нет 'price_range' и других лишних столбцов.")
                else:
                    preds = model.predict(df)
                    df['price_range'] = preds
                    st.write("Результаты предсказания:")
                    st.dataframe(df)
                    csv = df.to_csv(index=False, encoding='utf-8')
                    st.download_button(
                        label="📥 Скачать результаты (CSV)",
                        data=csv,
                        file_name="предсказания_ценовых_диапазонов.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"❌ Ошибка при обработке файла: {str(e)}")