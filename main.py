import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import timm
import os
import json
import csv
import time
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt
from fpdf import FPDF

TRAIN_DIR = 'PlantVillage/train'
VALID_DIR = 'PlantVillage/valid'
WEIGHTS_DIR = 'PlantVillage'
REPORTS_DIR = 'reports'
NUM_CLASSES = 38
NUM_EPOCHS = 5
BATCH_SIZE = 32

os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

print('Загрузка датасета')
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(VALID_DIR, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f'Обучающая выборка: {len(train_dataset)} изображений')
print(f'Валидационная выборка: {len(val_dataset)} изображений')
print(f'Количество классов: {len(train_dataset.classes)}')

training_results = {
    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'device': '',
    'gpu_name': '',
    'train_size': len(train_dataset),
    'val_size': len(val_dataset),
    'num_classes': NUM_CLASSES,
    'num_epochs': NUM_EPOCHS,
    'batch_size': BATCH_SIZE,
    'models': []
}

def train_model(model, model_name, num_epochs=NUM_EPOCHS):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f'\n{"="*70}')
    print(f'=== Обучение {model_name.upper()} ===')
    print(f'Устройство: {str(device).upper()}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Эпох: {num_epochs}')
    print(f'Batch size: {BATCH_SIZE}')
    print(f'Размер обучающей выборки: {len(train_dataset)} изображений')
    print(f'{"="*70}\n')
    
    if device.type == 'cpu':
        print('ВНИМАНИЕ: Обучение на CPU будет очень медленным!')
    else:
        print(f'Обучение на GPU: {torch.cuda.get_device_name(0)}')
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model_results = {
        'name': model_name,
        'device': str(device),
        'num_epochs': num_epochs,
        'batch_size': BATCH_SIZE,
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'epochs': [],
        'total_time_minutes': 0,
        'model_size_mb': 0,
        'weights_path': ''
    }
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        batch_count = 0
        
        epoch_start = time.time()
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}', leave=True)
        
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            batch_count += 1
            
            if batch_count % 10 == 0:
                pbar.set_postfix({
                    'loss': f'{running_loss/batch_count:.4f}',
                    'acc': f'{100.*correct/total:.2f}%',
                    'images': total
                })
        
        epoch_time = time.time() - epoch_start
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total

        model_results['epochs'].append({
            'epoch': epoch + 1,
            'loss': round(epoch_loss, 4),
            'accuracy': round(epoch_acc, 2),
            'time_minutes': round(epoch_time / 60, 2)
        })
        
        print(f'\nEpoch {epoch+1} завершена за {epoch_time/60:.2f} минут')
        print(f'  Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')
        
        # Сохранение после каждой эпохи (бэкап)
        save_path = os.path.join(WEIGHTS_DIR, f'{model_name}_epoch{epoch+1}.pth')
        torch.save(model.state_dict(), save_path)
        print(f'  Бэкап: {save_path}\n')
    
    total_time = time.time() - start_time
    
    final_path = os.path.join(WEIGHTS_DIR, f'{model_name}.pth')
    torch.save(model.state_dict(), final_path)
    model_size_mb = os.path.getsize(final_path) / (1024 * 1024)
    
    model_results['total_time_minutes'] = round(total_time / 60, 2)
    model_results['model_size_mb'] = round(model_size_mb, 2)
    model_results['weights_path'] = final_path
    model_results['final_loss'] = model_results['epochs'][-1]['loss']
    model_results['final_accuracy'] = model_results['epochs'][-1]['accuracy']
    
    training_results['models'].append(model_results)
    
    print(f'{model_name} обучена за {total_time/60:.2f} минут')
    print(f'Финальные веса: {final_path} ({model_size_mb:.2f} MB)\n')
    
    return model

def save_results_json(filename='training_results.json'):
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(training_results, f, ensure_ascii=False, indent=2)
    print(f'JSON сохранен: {filename}')

def save_results_txt(filename='training_report.txt'):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("ОТЧЕТ ПО ОБУЧЕНИЮ МОДЕЛЕЙ\n")
        f.write("Классификация болезней растений (PlantVillage)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Дата: {training_results['timestamp']}\n")
        f.write(f"Устройство: {training_results['device']}\n")
        if training_results['gpu_name']:
            f.write(f"GPU: {training_results['gpu_name']}\n")
        f.write(f"Всего моделей: {len(training_results['models'])}\n")
        f.write(f"Эпох: {training_results['num_epochs']}\n")
        f.write(f"Batch size: {training_results['batch_size']}\n")
        f.write(f"Обучающая выборка: {training_results['train_size']}\n")
        f.write(f"Валидационная выборка: {training_results['val_size']}\n")
        f.write(f"Количество классов: {training_results['num_classes']}\n")
        f.write("=" * 80 + "\n\n")
        
        for i, model in enumerate(training_results['models'], 1):
            f.write(f"МОДЕЛЬ {i}: {model['name'].upper()}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Устройство: {model['device']}\n")
            f.write(f"Эпох: {model['num_epochs']}\n")
            f.write(f"Общее время обучения: {model['total_time_minutes']:.2f} минут\n")
            f.write(f"Размер модели: {model['model_size_mb']:.2f} MB\n")
            f.write(f"Финальный Loss: {model['final_loss']:.4f}\n")
            f.write(f"Финальная Accuracy: {model['final_accuracy']:.2f}%\n")
            f.write(f"Путь к весам: {model['weights_path']}\n\n")
            
            f.write("Результаты по эпохам:\n")
            for epoch in model['epochs']:
                f.write(f"  Эпоха {epoch['epoch']}: Loss={epoch['loss']:.4f}, "
                       f"Accuracy={epoch['accuracy']:.2f}%, "
                       f"Время={epoch['time_minutes']:.2f} мин\n")
            
            f.write("\n" + "=" * 80 + "\n\n")
    
    print(f'TXT сохранен: {filename}')

def save_results_csv(filename='training_results.csv'):
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Модель', 'Эпоха', 'Loss', 'Accuracy (%)', 'Время (мин)'])
        
        for model in training_results['models']:
            for epoch in model['epochs']:
                writer.writerow([
                    model['name'],
                    epoch['epoch'],
                    epoch['loss'],
                    epoch['accuracy'],
                    epoch['time_minutes']
                ])
    
    print(f'CSV сохранен: {filename}')

def generate_charts():
    """Генерирует 4 графика для отчета"""
    print('Генерируем графики...')
    
    # Цвета для моделей
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']

    plt.figure(figsize=(10, 6))
    for i, model in enumerate(training_results['models']):
        epochs = [e['epoch'] for e in model['epochs']]
        losses = [e['loss'] for e in model['epochs']]
        plt.plot(epochs, losses, marker='o', linewidth=2, 
                label=model['name'], color=colors[i % len(colors)])
    
    plt.xlabel('Эпоха', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Динамика Loss по моделям', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, 'loss_chart.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    for i, model in enumerate(training_results['models']):
        epochs = [e['epoch'] for e in model['epochs']]
        accuracies = [e['accuracy'] for e in model['epochs']]
        plt.plot(epochs, accuracies, marker='s', linewidth=2, 
                label=model['name'], color=colors[i % len(colors)])
    
    plt.xlabel('Эпоха', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Динамика Accuracy по моделям', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, 'accuracy_chart.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    names = [m['name'] for m in training_results['models']]
    final_accs = [m['final_accuracy'] for m in training_results['models']]
    
    bars = plt.bar(names, final_accs, color=colors[:len(names)], edgecolor='black')
    plt.xlabel('Модель', fontsize=12)
    plt.ylabel('Финальная Accuracy (%)', fontsize=12)
    plt.title('Сравнение финальной точности моделей', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, acc in zip(bars, final_accs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, 'final_accuracy_chart.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    times = [m['total_time_minutes'] for m in training_results['models']]
    bars = plt.barh(names, times, color=colors[:len(names)], edgecolor='black')
    plt.xlabel('Время обучения (минуты)', fontsize=12)
    plt.ylabel('Модель', fontsize=12)
    plt.title('Время обучения моделей', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    
    for bar, t in zip(bars, times):
        plt.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2, 
                f'{t:.2f} мин', ha='left', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, 'training_time_chart.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(10, 6))
    sizes = [m['model_size_mb'] for m in training_results['models']]
    bars = plt.bar(names, sizes, color=colors[:len(names)], edgecolor='black')
    plt.xlabel('Модель', fontsize=12)
    plt.ylabel('Размер (MB)', fontsize=12)
    plt.title('Размер моделей (веса)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    for bar, s in zip(bars, sizes):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{s:.1f} MB', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, 'model_size_chart.png'), dpi=150)
    plt.close()
    
    print(f'5 графиков сохранены в папку {REPORTS_DIR}/')

def save_results_pdf(filename='training_report.pdf'):
    print('Создаем PDF-отчет...')
    
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    font_path = 'C:/Windows/Fonts/arial.ttf'
    if os.path.exists(font_path):
        pdf.add_font('Arial', '', font_path, uni=True)
        pdf.add_font('Arial', 'B', font_path, uni=True)
        font_name = 'Arial'
    else:
        alt_fonts = [
            'C:/Windows/Fonts/dejavu/DejaVuSans.ttf',
            'C:/Windows/Fonts/times.ttf',
        ]
        font_name = 'Helvetica'
        for fp in alt_fonts:
            if os.path.exists(fp):
                try:
                    pdf.add_font('Custom', '', fp, uni=True)
                    pdf.add_font('Custom', 'B', fp, uni=True)
                    font_name = 'Custom'
                    break
                except:
                    pass
    
    pdf.add_page()
    pdf.set_font(font_name, 'B', 22)
    pdf.cell(0, 60, '', ln=True)
    pdf.cell(0, 15, 'ОТЧЕТ', ln=True, align='C')
    pdf.cell(0, 15, 'ПО РЕЗУЛЬТАТАМ ОБУЧЕНИЯ', ln=True, align='C')
    pdf.cell(0, 15, 'НЕЙРОННЫХ СЕТЕЙ', ln=True, align='C')
    pdf.ln(10)
    pdf.set_font(font_name, '', 14)
    pdf.cell(0, 10, 'Классификация болезней растений', ln=True, align='C')
    pdf.cell(0, 10, 'Датасет: PlantVillage (38 классов)', ln=True, align='C')
    pdf.ln(20)
    pdf.set_font(font_name, '', 12)
    pdf.cell(0, 10, f'Дата: {training_results["timestamp"]}', ln=True, align='C')
    pdf.cell(0, 10, f'Устройство: {training_results["device"]}', ln=True, align='C')
    if training_results['gpu_name']:
        pdf.cell(0, 10, f'GPU: {training_results["gpu_name"]}', ln=True, align='C')
    pdf.cell(0, 10, f'Всего моделей: {len(training_results["models"])}', ln=True, align='C')
    pdf.cell(0, 10, f'Обучающая выборка: {training_results["train_size"]} изображений', ln=True, align='C')
    
    pdf.add_page()
    pdf.set_font(font_name, 'B', 16)
    pdf.cell(0, 15, 'Сводная таблица результатов', ln=True, align='C')
    pdf.ln(5)
    
    pdf.set_font(font_name, 'B', 9)
    pdf.set_fill_color(200, 220, 255)
    col_widths = [38, 22, 25, 28, 28, 28]
    headers = ['Модель', 'Эпох', 'Loss', 'Accuracy (%)', 'Время (мин)', 'Размер (MB)']
    
    for i, header in enumerate(headers):
        pdf.cell(col_widths[i], 10, header, border=1, align='C', fill=True)
    pdf.ln()
    
    pdf.set_font(font_name, '', 9)
    for model in training_results['models']:
        pdf.cell(col_widths[0], 8, model['name'], border=1, align='L')
        pdf.cell(col_widths[1], 8, str(model['num_epochs']), border=1, align='C')
        pdf.cell(col_widths[2], 8, f"{model['final_loss']:.4f}", border=1, align='C')
        pdf.cell(col_widths[3], 8, f"{model['final_accuracy']:.2f}", border=1, align='C')
        pdf.cell(col_widths[4], 8, f"{model['total_time_minutes']:.2f}", border=1, align='C')
        pdf.cell(col_widths[5], 8, f"{model['model_size_mb']:.2f}", border=1, align='C')
        pdf.ln()

    pdf.add_page()
    pdf.set_font(font_name, 'B', 16)
    pdf.cell(0, 15, 'Динамика Loss по моделям', ln=True, align='C')
    pdf.image(os.path.join(REPORTS_DIR, 'loss_chart.png'), x=10, y=35, w=190)

    pdf.add_page()
    pdf.set_font(font_name, 'B', 16)
    pdf.cell(0, 15, 'Динамика Accuracy по моделям', ln=True, align='C')
    pdf.image(os.path.join(REPORTS_DIR, 'accuracy_chart.png'), x=10, y=35, w=190)

    pdf.add_page()
    pdf.set_font(font_name, 'B', 16)
    pdf.cell(0, 15, 'Сравнение финальной точности', ln=True, align='C')
    pdf.image(os.path.join(REPORTS_DIR, 'final_accuracy_chart.png'), x=10, y=35, w=190)

    pdf.add_page()
    pdf.set_font(font_name, 'B', 16)
    pdf.cell(0, 15, 'Время обучения моделей', ln=True, align='C')
    pdf.image(os.path.join(REPORTS_DIR, 'training_time_chart.png'), x=10, y=35, w=190)

    pdf.add_page()
    pdf.set_font(font_name, 'B', 16)
    pdf.cell(0, 15, 'Размер моделей (веса)', ln=True, align='C')
    pdf.image(os.path.join(REPORTS_DIR, 'model_size_chart.png'), x=10, y=35, w=190)

    pdf.add_page()
    pdf.set_font(font_name, 'B', 16)
    pdf.cell(0, 15, 'Детальная информация по моделям', ln=True, align='C')
    pdf.ln(5)
    
    for i, model in enumerate(training_results['models'], 1):
        pdf.set_font(font_name, 'B', 14)
        pdf.cell(0, 12, f'{i}. {model["name"].upper()}', ln=True)
        
        pdf.set_font(font_name, '', 11)
        pdf.cell(0, 8, f'Устройство: {model["device"]}', ln=True)
        pdf.cell(0, 8, f'Эпох обучения: {model["num_epochs"]}', ln=True)
        pdf.cell(0, 8, f'Batch size: {model["batch_size"]}', ln=True)
        pdf.cell(0, 8, f'Общее время обучения: {model["total_time_minutes"]:.2f} минут', ln=True)
        pdf.cell(0, 8, f'Размер модели: {model["model_size_mb"]:.2f} MB', ln=True)
        pdf.cell(0, 8, f'Финальный Loss: {model["final_loss"]:.4f}', ln=True)
        pdf.cell(0, 8, f'Финальная Accuracy: {model["final_accuracy"]:.2f}%', ln=True)
        pdf.cell(0, 8, f'Путь к весам: {model["weights_path"]}', ln=True)
        
        pdf.ln(3)
        pdf.set_font(font_name, 'B', 11)
        pdf.cell(0, 8, 'Результаты по эпохам:', ln=True)
        
        pdf.set_font(font_name, '', 10)
        for epoch in model['epochs']:
            pdf.cell(0, 7, 
                    f'  Эпоха {epoch["epoch"]}: Loss={epoch["loss"]:.4f}, '
                    f'Accuracy={epoch["accuracy"]:.2f}%, '
                    f'Время={epoch["time_minutes"]:.2f} мин', 
                    ln=True)
        
        pdf.ln(5)

    pdf.add_page()
    pdf.set_font(font_name, 'B', 16)
    pdf.cell(0, 15, 'Выводы', ln=True, align='C')
    pdf.ln(5)
    
    best_model = max(training_results['models'], key=lambda x: x['final_accuracy'])
    fastest_model = min(training_results['models'], key=lambda x: x['total_time_minutes'])
    smallest_model = min(training_results['models'], key=lambda x: x['model_size_mb'])
    
    pdf.set_font(font_name, '', 12)
    pdf.multi_cell(0, 8, 
        f'1. Лучшая точность: {best_model["name"]} ({best_model["final_accuracy"]:.2f}%)\n\n'
        f'2. Самое быстрое обучение: {fastest_model["name"]} ({fastest_model["total_time_minutes"]:.2f} мин)\n\n'
        f'3. Самая компактная модель: {smallest_model["name"]} ({smallest_model["model_size_mb"]:.2f} MB)\n\n'
        f'4. Общая дата обучения: {training_results["timestamp"]}\n\n'
        f'5. Всего обучено моделей: {len(training_results["models"])}\n\n'
        f'6. Размер обучающей выборки: {training_results["train_size"]} изображений\n\n'
        f'7. Количество классов: {training_results["num_classes"]}'
    )
    
    # Сохраняем PDF
    pdf.output(filename)
    print(f'PDF-отчет сохранен: {filename}')

if __name__ == '__main__':
    print('\n' + '='*70)
    print('НАЧИНАЕМ ОБУЧЕНИЕ 5 МОДЕЛЕЙ')
    print('='*70 + '\n')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    training_results['device'] = str(device)
    if device.type == 'cuda':
        training_results['gpu_name'] = torch.cuda.get_device_name(0)

    print('\nЗагружаем ResNet-50...')
    model_resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model_resnet.fc = nn.Linear(model_resnet.fc.in_features, NUM_CLASSES)
    model_resnet = train_model(model_resnet, 'resnet50', num_epochs=NUM_EPOCHS)

    print('\nЗагружаем EfficientNet-B0...')
    model_efficientnet = timm.create_model('efficientnet_b0', pretrained=True, num_classes=NUM_CLASSES)
    model_efficientnet = train_model(model_efficientnet, 'efficientnet_b0', num_epochs=NUM_EPOCHS)

    print('\nЗагружаем MobileNetV2...')
    model_mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model_mobilenet.classifier[1] = nn.Linear(model_mobilenet.last_channel, NUM_CLASSES)
    model_mobilenet = train_model(model_mobilenet, 'mobilenet_v2', num_epochs=NUM_EPOCHS)

    print('\nЗагружаем DenseNet-121...')
    model_densenet = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    model_densenet.classifier = nn.Linear(model_densenet.classifier.in_features, NUM_CLASSES)
    model_densenet = train_model(model_densenet, 'densenet121', num_epochs=NUM_EPOCHS)

    print('\nЗагружаем Vision Transformer...')
    model_vit = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=NUM_CLASSES)
    model_vit = train_model(model_vit, 'vit', num_epochs=NUM_EPOCHS)
    
    print('\n' + '='*70)
    print('ВСЕ 5 МОДЕЛЕЙ УСПЕШНО ОБУЧЕНЫ!')
    print('='*70 + '\n')

    print('\nСОХРАНЯЕМ РЕЗУЛЬТАТЫ...\n')
    save_results_json('training_results.json')
    save_results_txt('training_report.txt')
    save_results_csv('training_results.csv')

    generate_charts()
    save_results_pdf('training_report.pdf')
    
    print('\n' + '='*70)
    print('ВСЕ ГОТОВО!')
    print('='*70)
    print('\nСозданные файлы:')
    print('  training_results.json - структурированные данные')
    print('  training_report.txt   - текстовый отчет')
    print('  training_results.csv  - таблица для Excel')
    print('  training_report.pdf   - PDF-отчет с графиками')
    print(f'  {REPORTS_DIR}/             - 5 графиков в PNG')
    print(f'  {WEIGHTS_DIR}/             - веса моделей (.pth)')
    print('\nТеперь можно запускать приложение: python app.py')
    print('='*70 + '\n')