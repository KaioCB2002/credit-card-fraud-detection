import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


def main():
    # 1. Carregamento dos Dados
    print("Carregando os dados...")
    url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
    df = pd.read_csv(url)

    # 2. Exploração Inicial
    print("\nDistribuição das classes (Fraude vs Normal):")
    print(df["Class"].value_counts(normalize=True))

    # 3. Pré-processamento
    print("\nProcessando os dados...")
    # Correção 1: Adicionados os parênteses no StandardScaler()
    scaler = StandardScaler()

    df["Amount_log"] = np.log1p(df["Amount"])
    df["Amount_Scaled"] = scaler.fit_transform(df[["Amount"]])

    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Correção 2: Adicionado o y_train que estava faltando no desempacotamento
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.3, random_state=42
    )

    # 4. Treinamento do Modelo
    print("\nTreinando o modelo de Regressão Logística...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # 5. Avaliação
    print("\nAvaliando o modelo:")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()