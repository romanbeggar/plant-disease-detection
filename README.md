# Диагностика болезней растений (Plant Disease Detection)

Система компьютерного зрения для классификации болезней сельскохозяйственных растений по изображениям листьев. Разработана в рамках производственной практики по направлению 09.03.01 "Информатика и вычислительная техника".

## Описание проекта

Проект реализует полный цикл разработки прикладной системы компьютерного зрения:
- Подготовка и аугментация датасета PlantVillage (87 000 изображений, 38 классов)
- Обучение и сравнение 5 архитектур нейронных сетей
- Разработка десктопного приложения для диагностики
- Анализ устойчивости моделей к плохим условиям съёмки

## Обученные архитектуры

| Модель | Accuracy (валидация) | Accuracy (реальные фото) | Размер | Время обучения |
|--------|---------------------|--------------------------|--------|----------------|
| ResNet-50 | 95.47% | 9.09% | 90.28 MB | 17.87 мин |
| **EfficientNet-B0** | **96.00%** | **9.09%** | **15.76 MB** | **15.04 мин** |
| MobileNetV2 | 94.83% | 9.09% | 8.90 MB | 13.34 мин |
| DenseNet-121 | 94.70% | 9.09% | 27.26 MB | 20.05 мин |
| ViT-B/16 | 22.25% | 0.00% | 327.45 MB | 34.48 мин |

Лучшая модель: EfficientNet-B0 (баланс точности, размера и скорости)

## Установка и запуск

### 1. Клонирование репозитория

    git clone https://github.com/ТВОЙ_НИК/plant-disease-detection.git
    cd plant-disease-detection

### 2. Создание виртуального окружения

    python -m venv .venv
    .venv\Scripts\activate

### 3. Установка PyTorch (с поддержкой CUDA)

Так как проект требует специфичных версий PyTorch для работы с современными GPU, его необходимо установить отдельно до установки остальных зависимостей.

Для GPU с архитектурой Blackwell (RTX 50xx):

    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

Для других GPU (RTX 30xx, 40xx):

    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

Для CPU:

    pip install torch torchvision torchaudio

### 4. Установка остальных зависимостей

В репозитории находятся два файла зависимостей.

Вариант А (рекомендуется для чистой установки) - использовать резервный файл с базовыми версиями:

    pip install -r requirements-backup.txt

Вариант Б (если используется requirements.txt из pip freeze) - так как файл `requirements.txt` содержит точные версии пакетов из текущего окружения, устанавливаем остальные зависимости, игнорируя уже установленный PyTorch:

    pip install -r requirements.txt --ignore-installed torch torchvision torchaudio

### 5. Подготовка датасета

1. Скачать датасет PlantVillage с Kaggle: https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset
2. Распакуй в папку `PlantVillage/` со структурой:
PlantVillage/
- train/
-  - Apple___Apple_scab/
-  - Apple___Black_rot/
-  - (38 классов)
- valid/
-  - Apple___Apple_scab/
-  - (38 классов)
- test/

### 6. Обучение моделей

    python main.py

### 7. Оценка моделей

    python evaluate_models.py

### 8. Запуск приложения

    python app.py

## Структура проекта

    plant-disease-detection/
    ├── main.py                  # Скрипт обучения 5 моделей
    ├── evaluate_models.py       # Скрипт оценки метрик
    ├── app.py                   # Десктопное приложение
    ├── requirements.txt         # Зависимости (pip freeze)
    ├── requirements-backup.txt  # Базовые зависимости для чистой установки
    ├── .gitignore
    ├── README.md
    ├── PlantVillage/            # Датасет и веса моделей (не загружаются в git)
    │   ├── train/
    │   ├── valid/
    │   ├── resnet50.pth
    │   ├── efficientnet_b0.pth
    │   └── ...
    ├── reports/                 # Графики обучения
    └── evaluation_results/      # Результаты оценки

## Технологии

- Python 3.12+
- PyTorch 2.6+
- torchvision, timm
- CustomTkinter (GUI)
- scikit-learn, matplotlib, seaborn
- fpdf2 (генерация PDF)
