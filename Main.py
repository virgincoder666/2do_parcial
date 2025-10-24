import cv2
import torch
from PIL import Image
from transformers import OwlViTProcessor, OwlViTForObjectDetection
import numpy as np

# Cargar el modelo
print("Cargando modelo...")
processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
print("Modelo cargado!")

# Objetos a detectar (puedes modificar esta lista)
texts = [["a photo of a mango", "a photo of a lighter", "a photo of a pencil", 
          "a photo of squidward", "a photo of a minion", "a photo of a cup",
          "a photo of spongebob", "a photo of a person with a hat"]]

# Colores para las cajas (BGR para OpenCV)
colors = [
    (0, 0, 255),    # Rojo
    (255, 0, 0),    # Azul
    (0, 255, 0),    # Verde
    (0, 255, 255),  # Amarillo
    (255, 0, 255),  # Magenta
    (255, 255, 0),  # Cian
    (128, 0, 128),  # Púrpura
    (255, 165, 0),  # Naranja
]

# Iniciar captura de video
cap = cv2.VideoCapture(0)  # 0 para webcam, o ruta de video

# Configurar la resolución (opcional, para mejorar rendimiento)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Threshold de confianza
confidence_threshold = 0.1

# Para controlar la frecuencia de procesamiento (procesar cada N frames)
frame_skip = 5
frame_count = 0
last_results = None

print("Presiona 'q' para salir")
print("Presiona 's' para guardar un frame")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # Procesar solo cada N frames para mejor rendimiento
    if frame_count % frame_skip == 0:
        # Convertir frame de BGR (OpenCV) a RGB (PIL)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        
        # Procesar imagen con el modelo
        inputs = processor(text=texts, images=pil_image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Obtener tamaño de la imagen
        target_sizes = torch.Tensor([pil_image.size[::-1]])
        
        # Post-procesar las predicciones
        results = processor.post_process_object_detection(
            outputs=outputs, 
            threshold=confidence_threshold, 
            target_sizes=target_sizes
        )
        
        last_results = results
    
    # Dibujar las detecciones del último procesamiento
    if last_results is not None:
        i = 0
        text = texts[i]
        boxes, scores, labels = last_results[i]["boxes"], last_results[i]["scores"], last_results[i]["labels"]
        
        for idx, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            box = [int(i) for i in box.tolist()]
            confidence = round(score.item(), 2)
            
            # Seleccionar color
            color = colors[label % len(colors)]
            
            # Dibujar rectángulo
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            
            # Preparar texto
            label_text = f"{text[label].replace('a photo of a ', '').replace('a photo of ', '')}"
            full_text = f"{label_text}: {confidence}"
            
            # Calcular tamaño del texto
            (text_width, text_height), baseline = cv2.getTextSize(
                full_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )
            
            # Dibujar fondo para el texto
            cv2.rectangle(
                frame, 
                (box[0], box[1] - text_height - 10), 
                (box[0] + text_width, box[1]), 
                color, 
                -1
            )
            
            # Dibujar texto
            cv2.putText(
                frame, 
                full_text, 
                (box[0], box[1] - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                (255, 255, 255), 
                2
            )
    
    # Mostrar FPS aproximado
    fps_text = f"Processing every {frame_skip} frames"
    cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Mostrar frame
    cv2.imshow('Deteccion en Tiempo Real - Presiona Q para salir', frame)
    
    # Controles de teclado
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # Guardar frame actual
        cv2.imwrite('captura_deteccion.jpg', frame)
        print("Frame guardado como 'captura_deteccion.jpg'")

# Liberar recursos
cap.release()
cv2.destroyAllWindows()
print("Finalizado")