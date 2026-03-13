"""
Skrypt testowy LSTM do analizy wyników lotto.
Wczytuje dane CSV, przygotowuje sekwencje i skalowanie dla różnych gier.
"""

from __future__ import annotations

# Wyłączenie komunikatów TensorFlow (przed importem)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # 0=wszystko, 1=INFO, 2=WARNING, 3=tylko błędy
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"  # wyłącza komunikat oneDNN
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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


def encode_draws_to_multihot(draws: np.ndarray, max_value: int) -> np.ndarray:
    """Konwertuje losowania (N, num_numbers) na multi-hot (N, max_value)."""
    N = draws.shape[0]
    multihot = np.zeros((N, max_value), dtype=np.float32)
    for i in range(N):
        for num in draws[i]:
            idx = int(num) - 1  # liczby 1-based -> indeks 0-based
            if 0 <= idx < max_value:
                multihot[i, idx] = 1.0
    return multihot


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
    window_size: int,
    max_value: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Konwertuje dane na multi-hot i tworzy sekwencje.
    Zwraca: X (samples, window, max_value), y (samples, max_value)
    """
    data_multihot = encode_draws_to_multihot(data, max_value)
    X, y = create_sequences(data_multihot, window_size)
    return X, y


def build_model(max_value: int) -> keras.Model:
    """
    Buduje sieć LSTM do przewidywania prawdopodobieństw dla wszystkich liczb (1-max_value).
    Output: logity dla każdej możliwej liczby w zakresie gry.
    """
    model = keras.Sequential([
        layers.LSTM(100, return_sequences=True),
        layers.LSTM(50),
        layers.Dense(max_value),  # logity dla każdej liczby 1..max_value
    ])
    model.compile(
        optimizer="adam",
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
    )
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
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Krzywa uczenia modelu LSTM", fontsize=14)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"\n    Wykres zapisano do: {output_path}")


def _softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax z parametrem temperature. Wyższa temp = bardziej zróżnicowane wyniki."""
    logits = np.array(logits, dtype=np.float64)
    logits = logits / max(temperature, 1e-8)
    exp_logits = np.exp(logits - np.max(logits))
    return exp_logits / exp_logits.sum()


def _weighted_choice_unique(
    probs: np.ndarray, k: int, temperature: float = 1.0
) -> list[int]:
    """
    Wybiera k unikalnych liczb metodą ważonego losowania bez powtórzeń.
    probs: prawdopodobieństwa dla liczb 1..len(probs)
    temperature: >1 = więcej losowości, <1 = bardziej deterministyczne (top-k)
    """
    probs = _softmax_with_temperature(probs, temperature)
    probs = np.maximum(probs, 1e-10)  # unikaj zer
    numbers = list(range(1, len(probs) + 1))
    chosen: list[int] = []

    for _ in range(k):
        if len(numbers) == 0:
            break
        probs_remaining = np.array([probs[i - 1] for i in numbers])
        probs_remaining /= probs_remaining.sum()
        idx = np.random.choice(len(numbers), p=probs_remaining)
        chosen.append(numbers[idx])
        numbers.pop(idx)

    return sorted(chosen)


def predict_and_display(
    model: keras.Model,
    data: np.ndarray,
    window_size: int,
    max_value: int,
    num_numbers: int,
    temperature: float = 1.2,
) -> None:
    """
    Prognoza: model zwraca prawdopodobieństwa dla wszystkich liczb.
    Wybiera num_numbers unikalnych liczb (weighted random + temperature).
    temperature: >1 = bardziej zróżnicowane, <1 = bliżej top-k.
    """
    # Ostatnie losowania -> multi-hot
    last_draws = data[-window_size:]
    last_multihot = encode_draws_to_multihot(last_draws, max_value)
    X_pred = last_multihot.reshape(1, window_size, max_value)

    # Logity modelu (max_value wartości)
    logits = model.predict(X_pred, verbose=0)[0]

    # Wybór unikalnych liczb z temperature
    suggested = _weighted_choice_unique(logits, num_numbers, temperature)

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


def ask_window_size(data_len: int, min_window: int = 10) -> int:
    """Pyta użytkownika o rozmiar okna (liczba ostatnich losowań). Najnowsze są na końcu pliku."""
    max_window = data_len - 1  # potrzeba co najmniej 1 próbki na cel
    while True:
        try:
            prompt = f"Z ilu ostatnich losowań wybrać okno? ({min_window}-{max_window}, najnowsze na końcu): "
            val = int(input(prompt).strip())
            if min_window <= val <= max_window:
                return val
            print(f"    Podaj liczbę z zakresu {min_window}-{max_window}")
        except ValueError:
            print("    Podaj poprawną liczbę całkowitą")


def ask_temperature(default: float = 1.2) -> float:
    """Pyta o temperature (wyższa = więcej losowości). Enter = domyślna."""
    try:
        prompt = f"Temperature dla prognozy (Enter={default}, >1=zróżnicowane): "
        s = input(prompt).strip()
        if not s:
            return default
        val = float(s)
        if 0.1 <= val <= 5.0:
            return val
        print(f"    Użyto domyślnej {default}")
    except ValueError:
        pass
    return default


def main():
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
            # Wczytanie danych (najnowsze losowania na końcu pliku)
            data = load_lotto_data(config["file"], config["num_numbers"])
            print(f"    Wczytano {len(data)} losowań, każdy po {config['num_numbers']} liczb")

            # Pytanie o rozmiar okna
            window_size = ask_window_size(len(data))

            # Preprocessing: multi-hot encoding (max_value liczb)
            max_value = config["max_value"]
            num_numbers = config["num_numbers"]
            X, y = preprocess_and_window(data, window_size, max_value)

            print(f"\n    Kształt danych: X{X.shape}, y{y.shape}")
            print(f"    Model przewiduje prawdopodobieństwa dla liczb 1-{max_value}")

            # Budowanie i trening modelu
            print("\n>>> Buduję i trenuję model LSTM...")
            model = build_model(max_value)
            history = train_model(model, X, y, epochs=50, batch_size=32)

            # Wykres loss
            plot_loss_history(history)

            # Temperature dla prognozy
            temperature = ask_temperature()

            # Prognoza: unikalne liczby z temperature
            predict_and_display(
                model, data, window_size,
                max_value=max_value,
                num_numbers=num_numbers,
                temperature=temperature,
            )

        except FileNotFoundError:
            print(f"    BŁĄD: Nie znaleziono pliku {config['file']}")
        except Exception as e:
            print(f"    BŁĄD: {e}")
            import traceback
            traceback.print_exc()

        input("\nNaciśnij Enter, aby kontynuować...")


if __name__ == "__main__":
    main()
