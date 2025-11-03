# ⛽ Dashboard de Importaciones de Combustibles en Guatemala (2001-2025)

Este proyecto es un **dashboard interactivo** construido con **Python + Gradio + Plotly**, donde se visualizan y analizan las importaciones de combustibles en Guatemala.

Incluye **visualización exploratoria**, **análisis estadístico** y **predicción con Machine Learning**.

---

## 📂 Estructura del proyecto

- `app.py` → Código principal de la aplicación Gradio  
- `data/` → Archivos de importaciones de combustibles (Excel)  
- `requirements.txt` → Dependencias del proyecto  

---

## 🧠 Funcionalidades

### 🔍 Exploración de datos
- Series temporales
- Comparación entre combustibles
- Distribuciones anuales
- Heatmap mensual
- Tendencias trimestrales
- Crecimiento interanual
- Área apilada
- Violin plots
- Estadísticas descriptivas

### 🤖 Modelos de Predicción (ML)
Se entrenan 3 modelos:

| Modelo | Tipo |
|---|---|
| Regresión Lineal | Base |
| Random Forest | Ensamble |
| Gradient Boosting | Ensamble Boosting |

Métricas calculadas:
- MAE
- RMSE
- R² Score
- Error porcentual

---

## 💡 Librerías utilizadas

- Gradio  
- Plotly  
- Pandas  
- NumPy  
- Scikit-Learn  

---

## 🖥️ Uso de la aplicación

1. Seleccione el **rango de fechas**
2. Seleccione el **combustible**
3. Explore las **distintas pestañas**
4. En la sección de **ML**, genere predicciones y métricas

---

## 👨‍💻 Autores
**Pedro Pablo Guzmán**
**Mathew Cordero**
Universidad del Valle de Guatemala  
Curso: *Data Science / Visualización Interactiva*

---

## 📎 Enlace al dashboard
▶ **https://huggingface.co/spaces/ppguz/lab11**

---


¡Gracias por visitar este proyecto! 🚀