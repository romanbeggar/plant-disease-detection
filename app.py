import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import transforms, models
import timm
import json
from datetime import datetime
import os
from fpdf import FPDF

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# константы
WEIGHTS_DIR = "PlantVillage"
HISTORY_FILE = "history.json"
NUM_CLASSES = 38

# классы из датасета
CLASSES = [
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

# отношение названия классов с русскими названиями
CLASSES_RU = {
    'Apple___Apple_scab': 'Яблоня: Парша',
    'Apple___Black_rot': 'Яблоня: Черная гниль',
    'Apple___Cedar_apple_rust': 'Яблоня: Кедровая ржавчина',
    'Apple___healthy': 'Яблоня: Здорово',
    'Blueberry___healthy': 'Черника: Здорово',
    'Cherry___Powdery_mildew': 'Вишня: Мучнистая роса',
    'Cherry___healthy': 'Вишня: Здорово',
    'Corn___Cercospora_leaf_spot Gray_leaf_spot': 'Кукуруза: Пятнистость листьев',
    'Corn___Common_rust': 'Кукуруза: Обычная ржавчина',
    'Corn___Northern_Leaf_Blight': 'Кукуруза: Северный гельминтоспориоз',
    'Corn___healthy': 'Кукуруза: Здорово',
    'Grape___Black_rot': 'Виноград: Черная гниль',
    'Grape___Esca_(Black_Measles)': 'Виноград: Эска',
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': 'Виноград: Пятнистость листьев',
    'Grape___healthy': 'Виноград: Здорово',
    'Orange___Haunglongbing_(Citrus_greening)': 'Апельсин: Хуанлунбин',
    'Peach___Bacterial_spot': 'Персик: Бактериальная пятнистость',
    'Peach___healthy': 'Персик: Здорово',
    'Pepper_bell___Bacterial_spot': 'Перец: Бактериальная пятнистость',
    'Pepper_bell___healthy': 'Перец: Здорово',
    'Potato___Early_blight': 'Картофель: Ранний фитофтороз',
    'Potato___Late_blight': 'Картофель: Поздний фитофтороз',
    'Potato___healthy': 'Картофель: Здорово',
    'Raspberry___healthy': 'Малина: Здорово',
    'Soybean___healthy': 'Соя: Здорово',
    'Squash___Powdery_mildew': 'Кабачок: Мучнистая роса',
    'Strawberry___Leaf_scorch': 'Клубника: Ожог листьев',
    'Strawberry___healthy': 'Клубника: Здорово',
    'Tomato___Bacterial_spot': 'Томат: Бактериальная пятнистость',
    'Tomato___Early_blight': 'Томат: Ранний фитофтороз',
    'Tomato___Late_blight': 'Томат: Поздний фитофтороз',
    'Tomato___Leaf_Mold': 'Томат: Бурая пятнистость',
    'Tomato___Septoria_leaf_spot': 'Томат: Септориоз',
    'Tomato___Spider_mites Two-spotted_spider_mite': 'Томат: Паутинный клещ',
    'Tomato___Target_Spot': 'Томат: Целевая пятнистость',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Томат: Вирус желтой курчавости',
    'Tomato___Tomato_mosaic_virus': 'Томат: Вирус мозаики',
    'Tomato___healthy': 'Томат: Здорово'
}

# загрузка модулей
def load_model(model_name):
    """Загружает модель и её веса"""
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
    
    # загрузка весов
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Файл весов не найден: {weights_path}")
    
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    return model, device, weights_path

# функция для предсказания
def predict_image(model, device, image_path):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        top5_prob, top5_idx = torch.topk(probs, 5)
    
    results = []
    for i in range(5):
        class_name = CLASSES[top5_idx[i].item()]
        class_ru = CLASSES_RU.get(class_name, class_name)
        confidence = top5_prob[i].item() * 100
        results.append({
            'class': class_name,
            'class_ru': class_ru,
            'confidence': confidence
        })
    
    return results

# приложение
class PlantDiseaseApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        
        self.title("Диагностика болезней растений")
        self.geometry("1100x750")
        
        # загрузка истории
        self.history = self.load_history()
        
        # загруженные модели
        self.loaded_models = {}
        self.current_model_name = None
        self.current_model = None
        self.current_device = None
        
        # текущее изображение и результат
        self.current_image_path = None
        self.current_result = None
        
        # настройка UI
        self.setup_ui()
        
        # автоматическая загрузка модели по умолчанию при старте
        self.after(100, self.auto_load_default_model)
    
    def auto_load_default_model(self):
        default_model = self.model_var.get()  # "resnet50"
        self.status_label.configure(text=f"Загрузка {default_model}...", text_color="yellow")
        self.update()
        
        if self.load_model_lazy(default_model):
            self.status_label.configure(
                text=f"✓ {default_model} готова", 
                text_color="green"
            )
        else:
            self.status_label.configure(text="Ошибка загрузки модели", text_color="red")
    
    def load_history(self):
        if os.path.exists(HISTORY_FILE):
            try:
                with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return []
        return []
    
    def save_history(self):
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, ensure_ascii=False, indent=2)
    
    def load_model_lazy(self, model_name):
        if model_name not in self.loaded_models:
            try:
                model, device, path = load_model(model_name)
                self.loaded_models[model_name] = {
                    'model': model,
                    'device': device,
                    'path': path
                }
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось загрузить модель:\n{str(e)}")
                return False
        
        self.current_model_name = model_name
        self.current_model = self.loaded_models[model_name]['model']
        self.current_device = self.loaded_models[model_name]['device']
        return True
    
    def setup_ui(self):
        # левая панель
        left_frame = ctk.CTkFrame(self, width=350)
        left_frame.pack(side="left", fill="y", padx=10, pady=10)
        left_frame.pack_propagate(False)
        
        # заголовок
        title = ctk.CTkLabel(left_frame, text="Диагностика болезней\nрастений", 
                            font=ctk.CTkFont(size=22, weight="bold"))
        title.pack(pady=20)
        
        # выбор модели
        ctk.CTkLabel(left_frame, text="Выберите модель:", 
                    font=ctk.CTkFont(size=14)).pack(pady=(10, 5))
        
        # по умолчанию resnet50
        self.model_var = ctk.StringVar(value="resnet50")
        model_menu = ctk.CTkOptionMenu(
            left_frame,
            values=["resnet50", "efficientnet_b0", "mobilenet_v2", "densenet121", "vit"],
            variable=self.model_var,
            width=250,
            command=self.on_model_change
        )
        model_menu.pack(pady=5)
        
        # статус модели
        self.status_label = ctk.CTkLabel(left_frame, text="Загрузка модели...", 
                                        text_color="yellow")
        self.status_label.pack(pady=5)
        
        # кнопка загрузки изображения
        self.btn_load = ctk.CTkButton(left_frame, text="Загрузить изображение", 
                                     command=self.load_image, width=250, height=40)
        self.btn_load.pack(pady=20)
        
        # кнопка сохранения в историю
        self.btn_save = ctk.CTkButton(left_frame, text="Сохранить в историю", 
                                     command=self.save_to_history, width=250, height=40,
                                     state="disabled")
        self.btn_save.pack(pady=5)
        
        # кнопка экспорта PDF
        self.btn_export = ctk.CTkButton(left_frame, text="Экспорт в PDF", 
                                       command=self.export_pdf, width=250, height=40)
        self.btn_export.pack(pady=5)
        
        # статистика
        stats_frame = ctk.CTkFrame(left_frame)
        stats_frame.pack(pady=20, fill="x", padx=10)
        
        ctk.CTkLabel(stats_frame, text="Статистика", 
                    font=ctk.CTkFont(size=14, weight="bold")).pack(pady=5)
        self.stats_label = ctk.CTkLabel(stats_frame, 
                                       text=f"Обработано: {len(self.history)} изображений")
        self.stats_label.pack(pady=5)
        
        # предупреждение
        warning = ctk.CTkLabel(left_frame, 
                              text="Модель обучена на лабораторных данных.\nТочность может снижаться при наличии разных факторов.", 
                              text_color="orange", font=ctk.CTkFont(size=11),
                              wraplength=300)
        warning.pack(pady=10, padx=10)
        
        # правая панель
        right_frame = ctk.CTkFrame(self)
        right_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        
        # область изображения
        self.image_label = ctk.CTkLabel(right_frame, text="Загрузите изображение листа", 
                                       font=ctk.CTkFont(size=16), width=500, height=350)
        self.image_label.pack(pady=10)
        
        # результат
        self.result_label = ctk.CTkLabel(right_frame, text="", 
                                        font=ctk.CTkFont(size=18, weight="bold"))
        self.result_label.pack(pady=10)
        
        # топ-5 прогнозов
        self.top5_label = ctk.CTkLabel(right_frame, text="", 
                                      font=ctk.CTkFont(size=13), justify="left")
        self.top5_label.pack(pady=5)
    
    def on_model_change(self, choice):
        self.status_label.configure(text=f"Загрузка {choice}...", text_color="yellow")
        self.update()
        
        if self.load_model_lazy(choice):
            self.status_label.configure(
                text=f"✓ {choice} готова", 
                text_color="green"
            )
            
            # если фото уже загружено сразу анализ новой моделью
            if self.current_image_path is not None:
                self.status_label.configure(text=f"Анализ {choice}...", text_color="yellow")
                self.update()
                self._run_prediction()
        else:
            self.status_label.configure(text="Ошибка загрузки", text_color="red")
    
    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if not file_path:
            return
        
        # проверка загрузки модели
        model_name = self.model_var.get()
        if not self.load_model_lazy(model_name):
            return
        
        self.current_image_path = file_path
        
        # показать изображение
        try:
            img = Image.open(file_path)
            img.thumbnail((500, 350))
            photo = ImageTk.PhotoImage(img)
            self.image_label.configure(image=photo, text="")
            self.image_label.image = photo
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось открыть изображение:\n{str(e)}")
            return
        
        # запуск предсказания
        self._run_prediction()
    
    def _run_prediction(self):
        try:
            results = predict_image(self.current_model, self.current_device, self.current_image_path)
            self.current_result = results
            
            # показать результат
            top1 = results[0]
            self.result_label.configure(
                text=f"{top1['class_ru']}\nУверенность: {top1['confidence']:.2f}%"
            )
            
            # показать топ-5
            top5_text = "Топ-5 прогнозов:\n"
            for i, r in enumerate(results, 1):
                top5_text += f"{i}. {r['class_ru']}: {r['confidence']:.2f}%\n"
            self.top5_label.configure(text=top5_text)
            
            self.status_label.configure(text=f"✓ {self.current_model_name} готова", text_color="green")
            self.btn_save.configure(state="normal")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка предсказания:\n{str(e)}")
            self.status_label.configure(text="Ошибка анализа", text_color="red")
    
    def save_to_history(self):
        if not self.current_result or not self.current_image_path:
            return
        
        record = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'image': os.path.basename(self.current_image_path),
            'image_path': self.current_image_path,
            'model': self.current_model_name,
            'top1_class': self.current_result[0]['class_ru'],
            'top1_confidence': round(self.current_result[0]['confidence'], 2),
            'top5': [
                {'class': r['class_ru'], 'confidence': round(r['confidence'], 2)}
                for r in self.current_result
            ]
        }
        
        self.history.append(record)
        self.save_history()
        
        self.stats_label.configure(text=f"Обработано: {len(self.history)} изображений")
        messagebox.showinfo("Успех", "✓ Запись сохранена в историю!")
    
    def export_pdf(self):
        if not self.history:
            messagebox.showwarning("Ошибка", "История пуста!")
            return
        
        try:
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            
            font_path = 'C:/Windows/Fonts/arial.ttf'
            if os.path.exists(font_path):
                pdf.add_font('Arial', '', font_path, uni=True)
                pdf.add_font('Arial', 'B', font_path, uni=True)
                font_name = 'Arial'
            else:
                font_name = 'Helvetica'
            
            # титульная страница
            pdf.add_page()
            pdf.set_font(font_name, 'B', 20)
            pdf.cell(0, 60, '', ln=True)
            pdf.cell(0, 15, 'ОТЧЕТ', ln=True, align='C')
            pdf.cell(0, 15, 'ПО ДИАГНОСТИКЕ БОЛЕЗНЕЙ РАСТЕНИЙ', ln=True, align='C')
            pdf.ln(20)
            pdf.set_font(font_name, '', 14)
            pdf.cell(0, 10, f'Дата формирования: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 
                    ln=True, align='C')
            pdf.cell(0, 10, f'Всего записей: {len(self.history)}', ln=True, align='C')
            
            # таблица истории
            pdf.add_page()
            pdf.set_font(font_name, 'B', 16)
            pdf.cell(0, 15, 'История диагностики', ln=True, align='C')
            pdf.ln(5)
            
            # заголовки
            pdf.set_font(font_name, 'B', 10)
            pdf.set_fill_color(200, 220, 255)
            col_widths = [35, 50, 55, 25, 25]
            headers = ['Дата', 'Модель', 'Диагноз', 'Уверенность', 'Файл']
            
            for i, header in enumerate(headers):
                pdf.cell(col_widths[i], 10, header, border=1, align='C', fill=True)
            pdf.ln()
            
            # данные
            pdf.set_font(font_name, '', 8)
            for record in self.history[-30:]:  # последние 30 записей
                pdf.cell(col_widths[0], 7, record['timestamp'][:16], border=1, align='C')
                pdf.cell(col_widths[1], 7, record['model'], border=1, align='C')
                pdf.cell(col_widths[2], 7, record['top1_class'][:30], border=1, align='L')
                pdf.cell(col_widths[3], 7, f"{record['top1_confidence']:.1f}%", border=1, align='C')
                pdf.cell(col_widths[4], 7, record['image'][:15], border=1, align='L')
                pdf.ln()
            
            # статистика по моделям
            pdf.add_page()
            pdf.set_font(font_name, 'B', 16)
            pdf.cell(0, 15, 'Статистика по моделям', ln=True, align='C')
            pdf.ln(5)
            
            model_stats = {}
            for record in self.history:
                model = record['model']
                if model not in model_stats:
                    model_stats[model] = {'count': 0, 'total_conf': 0}
                model_stats[model]['count'] += 1
                model_stats[model]['total_conf'] += record['top1_confidence']
            
            pdf.set_font(font_name, 'B', 11)
            pdf.set_fill_color(200, 220, 255)
            pdf.cell(60, 10, 'Модель', border=1, align='C', fill=True)
            pdf.cell(40, 10, 'Обработано', border=1, align='C', fill=True)
            pdf.cell(50, 10, 'Средняя уверенность', border=1, align='C', fill=True)
            pdf.ln()
            
            pdf.set_font(font_name, '', 11)
            for model, stats in model_stats.items():
                avg_conf = stats['total_conf'] / stats['count']
                pdf.cell(60, 10, model, border=1, align='L')
                pdf.cell(40, 10, str(stats['count']), border=1, align='C')
                pdf.cell(50, 10, f"{avg_conf:.2f}%", border=1, align='C')
                pdf.ln()
            
            # сохранение
            filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            pdf.output(filename)
            messagebox.showinfo("Успех", f"✓ PDF сохранен:\n{filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось создать PDF:\n{str(e)}")

if __name__ == "__main__":
    app = PlantDiseaseApp()
    app.mainloop()