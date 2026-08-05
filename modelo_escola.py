# Importando as bibliotecas
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Dados dos alunos
X = [
    [2, 1],
    [4, 0],
    [1, 3],
    [3, 1],
    [5, 0],
    [2, 2]
]

# Resultados
y = [0, 1, 0, 1, 1, 0]

# Separando treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42
)

# Criando o modelo
modelo = LogisticRegression()

# Treinando
modelo.fit(X_train, y_train)

# Fazendo previsões
previsoes = modelo.predict(X_test)

# Calculando a acurácia
acuracia = accuracy_score(y_test, previsoes)

# Mostrando os resultados
print("=== RESULTADOS DO TESTE ===")
print(f"Previsões do modelo: {previsoes}")
print(f"Resultados reais: {y_test}")
print(f"Acurácia do modelo: {acuracia * 100}%")