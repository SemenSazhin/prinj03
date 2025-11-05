import streamlit as st
import pandas as pd


# Загрузка данных
@st.cache_data
def load_data():
    url = ('https://huggingface.co/datasets/ankislyakov/titanic/'
           'resolve/main/titanic_train.csv')
    return pd.read_csv(url, index_col='PassengerId')


titanic = load_data()

st.title("📊 Средний возраст пассажиров Титаника")
st.write("Анализ по классу обслуживания и количеству братьев/сестер/супругов")

# Выбор количества братьев/сестер (SibSp)
selected_sibsp = st.selectbox(
    "Выберите количество братьев/сестер/супругов (SibSp):",
    options=[0, 1, 2, 3, 4, 5, 6, 7, 8],
    index=0,
    help="SibSp = Number of Siblings/Spouses Aboard"
)

# Фильтруем данные по выбранному SibSp
filtered_data = titanic[titanic['SibSp'] == selected_sibsp]

if not filtered_data.empty:
    # Группируем по классу и считаем средний возраст
    result = filtered_data.groupby('Pclass')['Age'].agg(['mean', 'count'])
    result = result.round(2)
    result = result.rename(
        columns={'mean': 'Средний возраст', 'count': 'Количество пассажиров'}
    )
    result.index.name = 'Класс обслуживания'

    st.subheader(f"Средний возраст пассажиров с SibSp = {selected_sibsp}")
    st.dataframe(result, use_container_width=True)

    # Дополнительная информация
    st.write(
        f"**Общее количество пассажиров с {selected_sibsp} "
        f"братьями/сестрами/супругами:** {len(filtered_data)}"
    )

else:
    st.warning(f"❌ Нет данных для пассажиров с SibSp = {selected_sibsp}")


# Общая информация о данных
with st.expander("ℹ️ Пояснение к данным"):
    st.write("""
    **Pclass** - класс обслуживания:
    - 1 = Первый класс
    - 2 = Второй класс
    - 3 = Третий класс

    **SibSp** - количество братьев, сестер или супругов на борту
    **Age** - возраст пассажира
    """)
