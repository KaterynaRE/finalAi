from tkinterdnd2 import DND_FILES, TkinterDnD
import tkinter as tk
from tkinter import filedialog
from tensorflow.keras.models import load_model
from PIL import Image, ImageTk
import numpy as np
import os
from tkinter import ttk


# === Завантажуємо модель ===
model = load_model("model.h5")

class_names = [
    'літак', 'автомобіль', 'птах', 'кіт', 'олень',
    'собака', 'жаба', 'кінь', 'корабель', 'вантажівка'
]

def predict_image(image_path):
    img = Image.open(image_path).resize((32, 32))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    return predicted_class

def open_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")]
    )
    if file_path:
        show_image_and_predict(file_path)

def show_image_and_predict(file_path):
    img = Image.open(file_path)
    img.thumbnail((256, 256))
    img_tk = ImageTk.PhotoImage(img)
    label_img.config(image=img_tk)
    label_img.image = img_tk

    label_result.config(text="Розпізнаю...")

    # === показуємо прогрес ===
    progress.pack(pady=5)
    progress.start()

    root.update_idletasks()  # оновлення GUI

    # === обчислення ===
    result = predict_image(file_path)

    # === зупиняємо прогрес ===
    progress.stop()
    progress.pack_forget()

    label_result.config(text=f"Це: {result}")

def drop_image(event):
    paths = root.tk.splitlist(event.data)
    if paths:
        show_image_and_predict(paths[0])

# === GUI ===
root = TkinterDnD.Tk()
root.title("Розпізнавання зображень CIFAR-10")
root.geometry("400x400")

btn_open = tk.Button(root, text="Відкрити зображення", command=open_image)
btn_open.pack(pady=10)

label_img = tk.Label(root)
label_img.pack()

label_result = tk.Label(root, text="", font=("Arial", 14))
label_result.pack(pady=10)

# Активуємо drag-and-drop для перетягування
root.drop_target_register(DND_FILES)
root.dnd_bind('<<Drop>>', drop_image)

progress = ttk.Progressbar(root, mode="indeterminate")
progress.pack(pady=5)
progress.stop()
progress.pack_forget()


root.mainloop()
