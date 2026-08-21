import streamlit as st
import requests
from PIL import Image
import io

# Настройка страницы
st.set_page_config(page_title="Камень Ножницы Бумага", page_icon="", layout="centered")

st.title("Камень Ножницы Бумага")
st.markdown("Загрузите фотографию отходов, и модель определит их категорию для правильной утилизации.")

# Боковая панель с настройками
st.sidebar.header("Настройки")
API_URL = st.sidebar.text_input("URL FastAPI сервера", value="http://127.0.0.1:8000/predict")

# Загрузка файла
uploaded_file = st.file_uploader("Выберите изображение", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Отображаем загруженное фото
    image = Image.open(uploaded_file)
    st.image(image, caption="Загруженное изображение", use_container_width=True)

    if st.button("🔍 Определить категорию"):
        # Проверяем, что файл не пустой перед отправкой
        file_bytes = uploaded_file.getvalue()

        with st.spinner("Нейросеть анализирует фото..."):
            try:
                # Подготовка файла для отправки в FastAPI
                files = {"file": (uploaded_file.name, file_bytes, uploaded_file.type)}

                # Отправка запроса на сервер
                response = requests.post(API_URL, files=files, timeout=30)

                if response.status_code == 200:
                    result = response.json()
                    st.success("Анализ завершён!")

                    # Вывод результатов в три колонки
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("📦 Тип", result.get("Класс", "—"))
                    with col2:
                        st.metric("🔢 Индекс", result.get("Индекс", "—"))
                    with col3:
                        st.metric("🎯 Точность", result.get("Уверенность", "—"))

                else:
                    detail = response.json().get('detail', 'Неизвестная ошибка')
                    st.error(f"Ошибка сервера {response.status_code}: {detail}")

            except requests.exceptions.ConnectionError:
                st.error("❌ Не удалось подключиться к серверу. Убедитесь, что FastAPI (uvicorn) запущен.")
            except requests.exceptions.Timeout:
                st.error("⏱️ Сервер не ответил вовремя. Попробуйте еще раз.")
            except Exception as e:
                st.error(f"Произошла ошибка: {e}")
else:
    st.info("⬆️ Загрузите фотографию (JPG/PNG), чтобы начать классификацию.")


