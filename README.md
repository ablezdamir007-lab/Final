# YOLOv8n vs YOLOv8n + CBAM

Учебный проект по Object Detection: сравнение базовой YOLOv8n и варианта с attention-модулем CBAM.

## Цель
Оценить влияние Channel and Spatial Attention на качество обнаружения объектов и скорость инференса.

## Конфигурация
| Параметр | Значение |
|---|---|
| Framework | Ultralytics 8.3.40 |
| Baseline | YOLOv8n pretrained |
| Modified | YOLOv8n + CBAM |
| Dataset | COCO8 (4 train / 4 val images) |
| Epochs | 30 |
| Image size | 640 |
| Batch | 8 |
| Optimizer | SGD, lr=0.01, momentum=0.937 |
| Seed | 42 |
| CBAM | первые 3 блока C2f backbone |

## Структура
- `train.py` — обучение, оценка метрик и FPS.
- `cbam.py` — модуль CBAM и trainer, добавляющий его в модель.
- `report/report.md` — отчёт.
- `requirements.txt` — зависимости.

## Запуск
```bash
pip install -r requirements.txt
python train.py
```
Рекомендуется Google Colab с GPU. Ultralytics автоматически скачает pretrained weights и COCO8. Результаты сохраняются в `runs/`, таблица — в `runs/comparison_results.csv`.

## Метрики
Precision, Recall, mAP@0.5, mAP@0.5:0.95, FPS и число параметров. Числа не указаны заранее: они должны быть получены фактическим запуском.

## Ограничения
COCO8 содержит только 8 изображений и является демонстрационным набором, поэтому метрики нестабильны и не доказывают обобщающую способность. CBAM в текущем скрипте добавлен экспериментально через runtime-обёртку forward; для deployment нужна полноценная интеграция модуля в Ultralytics model YAML и проверка checkpoint portability.
