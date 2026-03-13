# Lotto LSTM – analiza szeregów czasowych

Projekt wykorzystujący sieć neuronową LSTM do analizy historycznych wyników lotto i generowania sugerowanych liczb na podstawie sekwencji poprzednich losowań.

## Obsługiwane gry

- **Lotto** – 6 liczb z zakresu 1–49
- **Mini Lotto** – 5 liczb z zakresu 1–49
- **Multi Multi** – 20 liczb z zakresu 1–80

## Wymagania

- **Python 3.9–3.12** (TensorFlow nie obsługuje jeszcze Python 3.14)
- Zależności z pliku `requirements.txt`

## Instalacja

### 1. Utworzenie wirtualnego środowiska

```powershell
python -m venv venv
```

> **Uwaga:** Jeśli masz Python 3.14 i błąd „No matching distribution found for tensorflow”, użyj Pythona 3.11 lub 3.12:
> ```powershell
> py -3.12 -m venv venv
> ```

### 2. Aktywacja venv

**PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```

**CMD:**
```cmd
venv\Scripts\activate.bat
```

### 3. Instalacja bibliotek

```powershell
pip install -r requirements.txt
```

## Struktura projektu

```
Lotto/
├── csv/
│   ├── wyniki-lotto.csv
│   ├── wyniki-minilotto.csv
│   └── wyniki-multimulti.csv
├── lotto_lstm_test.py
├── requirements.txt
└── README.md
```

## Uruchomienie

```powershell
python lotto_lstm_test.py
```

Skrypt oferuje menu wyboru gry. Po wyborze wczytuje dane, przygotowuje sekwencje i wyświetla informacje o kształcie danych.

## Funkcjonalności

- **Wczytywanie danych** – pliki CSV z katalogu `csv/`
- **Preprocessing** – skalowanie MinMax (0–1)
- **Windowing** – sekwencje z ostatnich 50 losowań do przewidzenia kolejnego
- **Model LSTM** – dwie warstwy LSTM (100 i 50 jednostek) + warstwa Dense
- **Trening** – konfigurowalne `epochs` i `batch_size`
- **Prognoza** – sugerowane liczby na podstawie ostatnich losowań
- **Wykres loss** – `plot_loss_history()` zapisuje `loss.png` do oceny overfittingu

## Rozwiązywanie problemów

**Błąd:** `No matching distribution found for tensorflow`  
**Przyczyna:** TensorFlow nie obsługuje Python 3.14.  
**Rozwiązanie:** Zainstaluj Python 3.11 lub 3.12 i utwórz venv: `py -3.12 -m venv venv`

## Uwagi

Wyniki mają charakter wyłącznie eksperymentalny. Losowanie liczb w lotto jest procesem losowym – sieć neuronowa nie może przewidzieć przyszłych wyników.
