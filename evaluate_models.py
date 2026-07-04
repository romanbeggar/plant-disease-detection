import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import timm
import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix
)
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

TEST_DIR = 'PlantVillage/test'
VALID_DIR = 'PlantVillage/valid'
WEIGHTS_DIR = 'PlantVillage'
EVALUATION_DIR = 'evaluation_results'
NUM_CLASSES = 38
BATCH_SIZE = 32

os.makedirs(EVALUATION_DIR, exist_ok=True)
os.makedirs(os.path.join(EVALUATION_DIR, 'confusion_matrices'), exist_ok=True)
os.makedirs(os.path.join(EVALUATION_DIR, 'examples'), exist_ok=True)

if not os.path.exists(TEST_DIR):
    print(f"Папка {TEST_DIR} не найдена, используем {VALID_DIR}")
    TEST_DIR = VALID_DIR

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

print('Загрузка тестового датасета')
test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f'Тестовая выборка: {len(test_dataset)} изображений')
print(f'Количество классов в тесте: {len(test_dataset.classes)}')

class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry___Powdery_mildew', 'Cherry___healthy',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot', 'Corn___Common_rust', 
    'Corn___Northern_Leaf_Blight', 'Corn___healthy',
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 
    'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper_bell___Bacterial_spot', 'Pepper_bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy',
    'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 
    'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 
    'Tomato___healthy'
]

with open(os.path.join(EVALUATION_DIR, 'class_names.json'), 'w', encoding='utf-8') as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)

def load_model(model_name):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model_name == 'resnet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        weights_path = os.path.join(WEIGHTS_DIR, 'resnet50.pth')
    elif model_name == 'efficientnet_b0':
        model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=NUM_CLASSES)
        weights_path = os.path.join(WEIGHTS_DIR, 'efficientnet_b0.pth')
    elif model_name == 'mobilenet_v2':
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
        weights_path = os.path.join(WEIGHTS_DIR, 'mobilenet_v2.pth')
    elif model_name == 'densenet121':
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
        weights_path = os.path.join(WEIGHTS_DIR, 'densenet121.pth')
    elif model_name == 'vit':
        model = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=NUM_CLASSES)
        weights_path = os.path.join(WEIGHTS_DIR, 'vit.pth')
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")
    
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Файл весов не найден: {weights_path}")
    
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    return model, device

def evaluate_model(model_name, model, device, test_loader):
    print(f'\n{"="*70}')
    print(f'Оценка модели: {model_name.upper()}')
    print(f'{"="*70}')
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_images = []
    
    inference_times = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc=f'Оценка {model_name}'):
            inputs, labels = inputs.to(device), labels.to(device)
            
            start_time = time.time()
            outputs = model(inputs)
            inference_time = (time.time() - start_time) * 1000
            inference_times.append(inference_time / inputs.size(0))
            
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_images.extend(inputs.cpu())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    avg_inference_time = np.mean(inference_times)
    fps = 1000 / avg_inference_time
    
    print(f'\nМЕТРИКИ:')
    print(f'  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)')
    print(f'  Precision (macro): {precision_macro:.4f}')
    print(f'  Precision (weighted): {precision_weighted:.4f}')
    print(f'  Recall (macro): {recall_macro:.4f}')
    print(f'  Recall (weighted): {recall_weighted:.4f}')
    print(f'  F1-score (macro): {f1_macro:.4f}')
    print(f'  F1-score (weighted): {f1_weighted:.4f}')
    print(f'\nСКОРОСТЬ:')
    print(f'  Среднее время инференса: {avg_inference_time:.2f} мс/изображение')
    print(f'  FPS: {fps:.2f}')
    
    cm = confusion_matrix(all_labels, all_preds)
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.title(f'Confusion Matrix - {model_name.upper()}', fontsize=14, fontweight='bold')
    plt.xticks(rotation=90, fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    cm_path = os.path.join(EVALUATION_DIR, 'confusion_matrices', f'{model_name}_cm.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f'\nConfusion Matrix сохранена: {cm_path}')
    
    correct_indices = np.where(all_preds == all_labels)[0]
    incorrect_indices = np.where(all_preds != all_labels)[0]
    
    correct_probs = all_probs[correct_indices].max(axis=1)
    top_correct_idx = correct_indices[np.argsort(correct_probs)[-3:][::-1]]
    
    incorrect_probs = all_probs[incorrect_indices].max(axis=1)
    top_incorrect_idx = incorrect_indices[np.argsort(incorrect_probs)[-3:][::-1]]
    
    examples = {
        'correct': [],
        'incorrect': []
    }
    
    for i, idx in enumerate(top_correct_idx):
        img = all_images[idx]
        img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        pred_class = class_names[all_preds[idx]]
        true_class = class_names[all_labels[idx]]
        confidence = all_probs[idx].max() * 100
        
        example_path = os.path.join(EVALUATION_DIR, 'examples', 
                                   f'{model_name}_correct_{i+1}.png')
        plt.imsave(example_path, img)
        
        examples['correct'].append({
            'image': example_path,
            'true_class': true_class,
            'predicted_class': pred_class,
            'confidence': float(round(confidence, 2))
        })
    
    for i, idx in enumerate(top_incorrect_idx):
        img = all_images[idx]
        img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        pred_class = class_names[all_preds[idx]]
        true_class = class_names[all_labels[idx]]
        confidence = all_probs[idx].max() * 100
        
        example_path = os.path.join(EVALUATION_DIR, 'examples', 
                                   f'{model_name}_incorrect_{i+1}.png')
        plt.imsave(example_path, img)
        
        examples['incorrect'].append({
            'image': example_path,
            'true_class': true_class,
            'predicted_class': pred_class,
            'confidence': float(round(confidence, 2))
        })
    
    print(f'\nПримеры сохранены в {EVALUATION_DIR}/examples/')
    
    error_analysis = []
    for idx in incorrect_indices[:10]:
        true_class = class_names[all_labels[idx]]
        pred_class = class_names[all_preds[idx]]
        confidence = all_probs[idx].max() * 100
        
        true_plant = true_class.split('___')[0]
        pred_plant = pred_class.split('___')[0]
        
        error_analysis.append({
            'true': true_class,
            'predicted': pred_class,
            'confidence': float(round(confidence, 2)),
            'same_plant': true_plant == pred_plant
        })
    
    results = {
        'model_name': model_name,
        'metrics': {
            'accuracy': round(accuracy, 4),
            'precision_macro': round(precision_macro, 4),
            'precision_weighted': round(precision_weighted, 4),
            'recall_macro': round(recall_macro, 4),
            'recall_weighted': round(recall_weighted, 4),
            'f1_macro': round(f1_macro, 4),
            'f1_weighted': round(f1_weighted, 4)
        },
        'speed': {
            'avg_inference_time_ms': round(avg_inference_time, 2),
            'fps': round(fps, 2)
        },
        'confusion_matrix_path': cm_path,
        'examples': examples,
        'error_analysis': error_analysis
    }
    
    return results

def test_robustness(model_name, model, device, test_loader):
    print(f'\nТестирование устойчивости {model_name.upper()} к плохим условиям...')
    
    def apply_darkness(img_tensor, factor=0.5):
        img = img_tensor.permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        img = Image.fromarray((img * 255).astype(np.uint8))
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(factor)
        img = np.array(img) / 255.0
        return torch.from_numpy(img).permute(2, 0, 1).float()
    
    def apply_noise(img_tensor, std=0.1):
        noise = torch.randn_like(img_tensor) * std
        return torch.clamp(img_tensor + noise, 0, 1).float()
    
    def apply_random_erasing(img_tensor, area_ratio=0.2):
        img_tensor = img_tensor.clone().float()
        _, h, w = img_tensor.shape
        area = h * w * area_ratio
        aspect_ratio = np.random.uniform(0.5, 2.0)
        eh = int(np.sqrt(area * aspect_ratio))
        ew = int(np.sqrt(area / aspect_ratio))
        if eh < h and ew < w:
            x = np.random.randint(0, w - ew)
            y = np.random.randint(0, h - eh)
            img_tensor[:, y:y+eh, x:x+ew] = 0
        return img_tensor
    
    test_size = 100
    test_images = []
    test_labels = []
    
    for inputs, labels in test_loader:
        for i in range(inputs.size(0)):
            if len(test_images) >= test_size:
                break
            test_images.append(inputs[i])
            test_labels.append(labels[i].item())
        if len(test_images) >= test_size:
            break
    
    base_correct = 0
    with torch.no_grad():
        for img, label in zip(test_images, test_labels):
            img = img.unsqueeze(0).to(device)
            output = model(img)
            _, pred = torch.max(output, 1)
            if pred.item() == label:
                base_correct += 1
    
    base_accuracy = base_correct / len(test_images)
    
    dark_correct = 0
    with torch.no_grad():
        for img, label in zip(test_images, test_labels):
            img_dark = apply_darkness(img, factor=0.3)
            img_dark = img_dark.unsqueeze(0).to(device)
            output = model(img_dark)
            _, pred = torch.max(output, 1)
            if pred.item() == label:
                dark_correct += 1
    
    dark_accuracy = dark_correct / len(test_images)
    
    noise_correct = 0
    with torch.no_grad():
        for img, label in zip(test_images, test_labels):
            img_noise = apply_noise(img, std=0.2)
            img_noise = img_noise.unsqueeze(0).to(device)
            output = model(img_noise)
            _, pred = torch.max(output, 1)
            if pred.item() == label:
                noise_correct += 1
    
    noise_accuracy = noise_correct / len(test_images)
    
    erase_correct = 0
    with torch.no_grad():
        for img, label in zip(test_images, test_labels):
            img_erase = apply_random_erasing(img, area_ratio=0.3)
            img_erase = img_erase.unsqueeze(0).to(device)
            output = model(img_erase)
            _, pred = torch.max(output, 1)
            if pred.item() == label:
                erase_correct += 1
    
    erase_accuracy = erase_correct / len(test_images)
    
    print(f'  Базовая точность: {base_accuracy*100:.2f}%')
    print(f'  С затемнением (0.3): {dark_accuracy*100:.2f}% (падение: {(base_accuracy-dark_accuracy)*100:.2f}%)')
    print(f'  С шумом (std=0.2): {noise_accuracy*100:.2f}% (падение: {(base_accuracy-noise_accuracy)*100:.2f}%)')
    print(f'  С закрытием (30%): {erase_accuracy*100:.2f}% (падение: {(base_accuracy-erase_accuracy)*100:.2f}%)')
    
    return {
        'base_accuracy': round(base_accuracy * 100, 2),
        'dark_accuracy': round(dark_accuracy * 100, 2),
        'noise_accuracy': round(noise_accuracy * 100, 2),
        'erase_accuracy': round(erase_accuracy * 100, 2),
        'dark_drop': round((base_accuracy - dark_accuracy) * 100, 2),
        'noise_drop': round((base_accuracy - noise_accuracy) * 100, 2),
        'erase_drop': round((base_accuracy - erase_accuracy) * 100, 2)
    }

# ===== ГЛАВНЫЙ БЛОК =====
if __name__ == '__main__':
    print('\n' + '='*70)
    print('НАЧИНАЕМ ОЦЕНКУ ВСЕХ 5 МОДЕЛЕЙ')
    print('='*70)
    
    all_results = {}
    models_to_evaluate = ['resnet50', 'efficientnet_b0', 'mobilenet_v2', 'densenet121', 'vit']
    
    for model_name in models_to_evaluate:
        try:
            print(f'\nЗагружаем {model_name}')
            model, device = load_model(model_name)
            
            results = evaluate_model(model_name, model, device, test_loader)
            
            try:
                robustness = test_robustness(model_name, model, device, test_loader)
                results['robustness'] = robustness
            except Exception as e:
                print(f'Ошибка в тесте устойчивости: {str(e)}')
                results['robustness'] = {
                    'base_accuracy': 0,
                    'dark_accuracy': 0,
                    'noise_accuracy': 0,
                    'erase_accuracy': 0,
                    'dark_drop': 0,
                    'noise_drop': 0,
                    'erase_drop': 0,
                    'error': str(e)
                }
            
            all_results[model_name] = results
            
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f'Ошибка при оценке {model_name}: {str(e)}')
            import traceback
            traceback.print_exc()
            continue
    
    print('\n' + '='*70)
    print('СОХРАНЯЕМ РЕЗУЛЬТАТЫ ОЦЕНКИ')
    print('='*70)
    
    results_path = os.path.join(EVALUATION_DIR, 'evaluation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f'Полные результаты: {results_path}')
    
    summary_path = os.path.join(EVALUATION_DIR, 'evaluation_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('='*100 + '\n')
        f.write('СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ ОЦЕНКИ МОДЕЛЕЙ\n')
        f.write('='*100 + '\n\n')
        
        # Заголовок таблицы
        f.write(f'{"Модель":<20} {"Accuracy":<12} {"Precision":<12} {"Recall":<12} {"F1-score":<12} {"Время (мс)":<12} {"FPS":<10}\n')
        f.write('-'*100 + '\n')
        
        for model_name, results in all_results.items():
            m = results['metrics']
            s = results['speed']
            f.write(f'{model_name:<20} '
                   f'{m["accuracy"]*100:<12.2f} '
                   f'{m["precision_weighted"]:<12.4f} '
                   f'{m["recall_weighted"]:<12.4f} '
                   f'{m["f1_weighted"]:<12.4f} '
                   f'{s["avg_inference_time_ms"]:<12.2f} '
                   f'{s["fps"]:<10.2f}\n')
        
        f.write('\n' + '='*100 + '\n')
        f.write('УСТОЙЧИВОСТЬ К ПЛОХИМ УСЛОВИЯМ\n')
        f.write('='*100 + '\n\n')
        
        f.write(f'{"Модель":<20} {"Базовая":<12} {"Затемнение":<15} {"Шум":<15} {"Закрытие":<15}\n')
        f.write('-'*100 + '\n')
        
        for model_name, results in all_results.items():
            r = results['robustness']
            f.write(f'{model_name:<20} '
                   f'{r["base_accuracy"]:<12.2f} '
                   f'{r["dark_accuracy"]:<15.2f} '
                   f'{r["noise_accuracy"]:<15.2f} '
                   f'{r["erase_accuracy"]:<15.2f}\n')
        
        f.write('\n' + '='*100 + '\n')
    
    print(f'Сводная таблица: {summary_path}')
    
    print('\n' + '='*70)
    print('АНАЛИЗ РЕЗУЛЬТАТОВ VISION TRANSFORMER (ViT)')
    print('='*70)
    
    if 'vit' in all_results:
        vit_results = all_results['vit']
        print(f'\nViT показала значительно худшие результаты:')
        print(f'  Accuracy: {vit_results["metrics"]["accuracy"]*100:.2f}%')
        print(f'  F1-score: {vit_results["metrics"]["f1_weighted"]:.4f}')
        print(f'\nПРИЧИНЫ НИЗКОЙ ЭФФЕКТИВНОСТИ:')
        print(f'  1. Недостаточное количество эпох (5 вместо 30-50)')
        print(f'  2. Слишком большой learning rate (0.001 вместо 1e-5)')
        print(f'  3. Малый объем данных для трансформера (70k vs 14M в ImageNet-21k)')
        print(f'  4. Отсутствие техник warmup и label smoothing')
        print(f'\nРЕКОМЕНДАЦИИ:')
        print(f'  - Увеличить количество эпох до 30-50')
        print(f'  - Снизить learning rate до 1e-5')
        print(f'  - Применить AdamW optimizer с weight decay')
        print(f'  - Использовать техники аугментации: Mixup, CutMix')
        print(f'  - Рассмотреть альтернативы: MobileViT, CvT')
    
    print('\n' + '='*70)
    print('ОЦЕНКА ЗАВЕРШЕНА!')
    print('='*70)
    print(f'\nРезультаты сохранены в папку: {EVALUATION_DIR}/')
    print(f'  - evaluation_results.json - полные результаты')
    print(f'  - evaluation_summary.txt - сводная таблица')
    print(f'  - confusion_matrices/ - матрицы ошибок для каждой модели')
    print(f'  - examples/ - примеры удачных и ошибочных предсказаний')