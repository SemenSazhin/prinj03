import pytest
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))
)


@pytest.fixture
def sample_titanic_data():
    """Создает тестовый датафрейм с пассажирами Титаника."""
    data = {
        'PassengerId': [1, 2, 3, 4, 5, 6, 7, 8],
        'Pclass': [1, 1, 2, 2, 3, 3, 1, 2],
        'Name': ['John', 'Jane', 'Bob', 'Alice',
                 'Charlie', 'Diana', 'Eve', 'Frank'],
        'Age': [30.0, 25.0, 22.0, 35.0, 28.0, 40.0, 32.0, 45.0],
        'SibSp': [0, 1, 0, 1, 2, 0, 1, 3]
    }
    return pd.DataFrame(data).set_index('PassengerId')


def test_age_calculation_by_pclass_and_sibsp(sample_titanic_data):
    """Тестирует корректность расчета среднего возраста по классам."""
    filtered_data = sample_titanic_data[sample_titanic_data['SibSp'] == 1]
    result = filtered_data.groupby('Pclass')['Age'].agg(['mean', 'count'])
    result = result.round(2)

    assert len(result) == 2
    assert result.loc[1, 'mean'] == 28.5
    assert result.loc[2, 'mean'] == 35.0


def test_no_data_for_sibsp(sample_titanic_data):
    """Тестирует случай без пассажиров с указанным SibSp."""
    filtered_data = sample_titanic_data[sample_titanic_data['SibSp'] == 10]
    assert filtered_data.empty


def test_passenger_count_by_sibsp(sample_titanic_data):
    """Тестирует подсчет количества пассажиров для разных SibSp."""
    filtered_data_0 = sample_titanic_data[sample_titanic_data['SibSp'] == 0]
    assert len(filtered_data_0) == 3
