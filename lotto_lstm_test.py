"""
Skrypt testowy LSTM do analizy wyników lotto.
Wczytuje dane CSV, przygotowuje sekwencje i skalowanie dla różnych gier.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
from tensorflow.keras import layers


# Konfiguracja gier: (ścieżka CSV, liczba losowanych liczb, maksymalna wartość)
GAME_CONFIG = {
    "1": {
        "name": "Lotto",
        "file": "csv/wyniki-lotto.csv",
        "num_numbers": 6,
        "max_value": 49,
    },
    "2": {
        "name": "Mini Lotto",
        "file": "csv/wyniki-minilotto.csv",
        "num_numbers": 5,
        "max_value": 49,
    },
    "3": {
        "name": "Multi Multi",
        "file": "csv/wyniki-multimulti.csv",
        "num_numbers": 20,
        "max_value": 80,
    },
}


def load_lotto_data(filepath: str, num_numbers: int) -> np.ndarray:
    """Wczytuje dane lotto z pliku CSV i zwraca macierz liczb."""
    full_path = os.path.join(os.path.dirname(__file__), filepath)
    df = pd.read_csv(full_path, sep=";", encoding="utf-8")

    # Kolumny L1, L2, ... Ln
    number_cols = [f"L{i}" for i in range(1, num_numbers + 1)]
    data = df[number_cols].values

    return data.astype(np.float32)


def create_sequences(
    data: np.ndarray, window_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tworzy sekwencje do uczenia LSTM.
    X: ostatnie window_size losowań
    y: kolejne losowanie (do przewidzenia)
    """
    X, y = [], []

    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)


def preprocess_and_window(
    data: np.ndarray,
    window_size: int = 50,
) -> tuple[np.ndarray, np.ndarray, MinMaxScaler]:
    """
    Skaluje dane (0-1) i tworzy sekwencje.
    Zwraca: X, y, scaler
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)

    X, y = create_sequences(data_scaled, window_size)

    return X, y, scaler


def build_model(num_outputs: int) -> keras.Model:
    """
    Buduje sieć LSTM do przewidywania wyników lotto.
    num_outputs: liczba losowanych kul w grze (5, 6 lub 20)
    """
    model = keras.Sequential([
        layers.LSTM(100, return_sequences=True),
        layers.LSTM(50),
        layers.Dense(num_outputs),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_model(
    model: keras.Model,
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
) -> keras.callbacks.History:
    """Trenuje model LSTM. Parametry epochs i batch_size można łatwo edytować."""
    return model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)


def plot_loss_history(history: keras.callbacks.History, output_path: str = "loss.png") -> None:
    """
    Generuje wykres loss w trakcie epok i zapisuje do pliku.
    Pomaga ocenić, czy model nie wpada w overfitting (przeuczenie).
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    epochs_range = range(1, len(history.history["loss"]) + 1)
    ax.plot(epochs_range, history.history["loss"], "b-", label="Loss (trening)", linewidth=2)

    if "val_loss" in history.history:
        ax.plot(epochs_range, history.history["val_loss"], "r--", label="Loss (walidacja)", linewidth=2)

    ax.set_xlabel("Epoka", fontsize=12)
    ax.set_ylabel("Loss (MSE)", fontsize=12)
    ax.set_title("Krzywa uczenia modelu LSTM", fontsize=14)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"\n    Wykres zapisano do: {output_path}")


def predict_and_display(
    model: keras.Model,
    scaler: MinMaxScaler,
    data: np.ndarray,
    window_size: int,
) -> None:
    """
    Po zakończeniu trenowania: pobiera ostatnie losowania, przepuszcza przez model,
    wykonuje inverse_transform i wyświetla posortowane sugerowane liczby.
    """
    # Ostatnie window_size losowań (potrzebne do sekwencji wejściowej)
    last_draws = data[-window_size:]
    last_draws_scaled = scaler.transform(last_draws)

    # Kształt wejścia: (1, window_size, num_numbers)
    X_pred = last_draws_scaled.reshape(1, window_size, -1)

    # Prognoza (wartości w skali 0-1)
    prediction_scaled = model.predict(X_pred, verbose=0)

    # Zamiana ułamków na konkretne liczby
    prediction_numbers = scaler.inverse_transform(prediction_scaled)

    # Zaokrąglenie do liczb całkowitych i posortowanie
    suggested = np.round(prediction_numbers[0]).astype(int)
    suggested = np.sort(suggested)

    print("\n" + "-" * 30)
    print("  Sugerowane liczby:")
    print("  " + " ".join(str(n) for n in suggested))
    print("-" * 30)


def show_menu() -> str:
    """Wyświetla menu wyboru gry."""
    print("\n" + "=" * 50)
    print("  ANALIZA SZEREGÓW CZASOWYCH - LOTTO LSTM")
    print("=" * 50)
    print("\nWybierz grę:")
    for key, config in GAME_CONFIG.items():
        print(f"  {key}. {config['name']} ({config['num_numbers']} liczb)")
    print("  0. Wyjście")
    print()

    return input("Twój wybór: ").strip()


def main():
    window_size = 50  # liczba ostatnich losowań do przewidzenia kolejnego

    while True:
        choice = show_menu()

        if choice == "0":
            print("Do widzenia!")
            break

        if choice not in GAME_CONFIG:
            print("Nieprawidłowy wybór. Spróbuj ponownie.")
            continue

        config = GAME_CONFIG[choice]
        print(f"\n>>> Wczytuję dane: {config['name']}")

        try:
            # Wczytanie danych
            data = load_lotto_data(config["file"], config["num_numbers"])
            print(f"    Wczytano {len(data)} losowań, każdy po {config['num_numbers']} liczb")

            # Preprocessing i windowing
            X, y, scaler = preprocess_and_window(data, window_size)

            print(f"\n    Kształt danych po przygotowaniu:")
            print(f"    X (sekwencje wejściowe): {X.shape}")
            print(f"      -> (próbki, okno={window_size} losowań, {config['num_numbers']} liczb)")
            print(f"    y (cele do przewidzenia): {y.shape}")
            print(f"      -> (próbki, {config['num_numbers']} liczb)")

            # Informacja o zakresie skalowania
            print(f"\n    Skalowanie MinMax: 0-1 (oryginalnie 1-{config['max_value']})")
            print(f"    Liczba próbek treningowych: {len(X)}")

        except FileNotFoundError:
            print(f"    BŁĄD: Nie znaleziono pliku {config['file']}")
        except Exception as e:
            print(f"    BŁĄD: {e}")

        input("\nNaciśnij Enter, aby kontynuować...")


if __name__ == "__main__":
    main()
