# 🫁 Detección de Tuberculosis con Deep Learning

> Sistema de diagnóstico asistido por IA para la clasificación automática de radiografías de tórax en casos de Tuberculosis (TB) utilizando Transfer Learning y Redes Neuronales Convolucionales.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange.svg)](https://mlflow.org/)

---

## 📖 Contenido

- [Contexto del Problema](#-contexto-del-problema)
- [Características del Proyecto](#-características-del-proyecto)
- [Dataset](#-dataset)
- [Arquitectura y Modelos](#-arquitectura-y-modelos)
- [Resultados](#-resultados)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Métricas de Evaluación](#-métricas-de-evaluación)
- [Contribuciones](#-contribuciones)
- [Limitaciones y Trabajo Futuro](#-limitaciones-y-trabajo-futuro)
- [Referencias](#-referencias)
- [Licencia](#-licencia)

---

## 🦠 Contexto del Problema

### ¿Qué es la Tuberculosis?

La **tuberculosis (TB)** es una enfermedad infecciosa causada por la bacteria *Mycobacterium tuberculosis*, que afecta principalmente los pulmones. Según la [Organización Mundial de la Salud (OMS)](https://www.who.int/teams/global-programme-on-tuberculosis-and-lung-health/tb-reports/global-tuberculosis-report-2024):

- 📊 **10.6 millones** de personas enfermaron de TB en 2023
- ⚰️ **1.25 millones** de muertes atribuidas a la enfermedad
- 💊 **410,000** casos de tuberculosis multirresistente (MDR-TB)
- 🌍 **95%** de los casos ocurren en países de bajos y medianos ingresos
- 🩺 Es curable y prevenible, pero la **detección temprana sigue siendo un reto**

### Manifestaciones Radiológicas

En radiografías de tórax, la TB puede presentar diversos patrones:

- **Infiltrados pulmonares**: opacidades en lóbulos superiores
- **Cavitaciones**: áreas de destrucción tisular
- **Nódulos**: masas redondeadas pequeñas
- **Consolidaciones**: zonas de pulmón no aireado
- **Derrame pleural**: acumulación de líquido en la pleura

La variabilidad en estas manifestaciones hace que el diagnóstico radiológico sea **complejo y dependiente de la experiencia clínica** del radiólogo.

### Desafíos del Diagnóstico Actual

#### Métodos Tradicionales

| Método | Ventajas | Desventajas |
|--------|----------|-------------|
| **Radiografía de tórax** | Rápida, no invasiva, ampliamente disponible | Interpretación subjetiva, dependiente del especialista |
| **Baciloscopia de esputo** | Específica | Sensibilidad limitada (50-80%), depende de calidad de muestra |
| **Cultivo bacteriano** | Estándar de oro, alta especificidad | Requiere 2-6 semanas para resultados |
| **Prueba molecular (GeneXpert)** | Rápida (2 horas), detecta resistencia | Costo elevado, requiere equipamiento especializado |

#### Barreras en Países en Desarrollo

- 🏥 Escasez de radiólogos (1 por cada 100,000 habitantes en regiones de África)
- 📍 Acceso limitado a equipos de rayos X en zonas rurales
- ⏰ Alta carga de trabajo en centros hospitalarios
- 📉 Variabilidad en interpretación diagnóstica (concordancia inter-observador: 60-80%)

---

## ✨ Características del Proyecto

Este proyecto desarrolla un **modelo de aprendizaje profundo** capaz de clasificar radiografías de tórax en dos categorías:

- ✅ **Healthy** (sano)
- 🔴 **TB** (tuberculosis)

### Enfoque Centrado en Uso Médico

- 🤝 **No reemplaza al profesional de la salud**, actúa como herramienta de apoyo diagnóstico
- 🎯 Prioriza la **sensibilidad** para minimizar falsos negativos
- 📊 Ofrece **métricas interpretables** para personal médico
- ⚡ Es **ligero y escalable** para entornos con recursos limitados

### Aplicaciones Potenciales

- 🔍 **Screening masivo** en poblaciones de alto riesgo
- 🏥 **Triaje clínico** en servicios de urgencias
- 📱 **Telemedicina** en zonas sin acceso a radiólogos
- 💻 **Dispositivos móviles** o unidades portátiles de diagnóstico

---

## 📊 Dataset

### Descripción

Se utiliza una muestra del **Sakha-TB dataset**, que contiene imágenes de rayos X de tórax en formato JPEG:

| Conjunto | Healthy | TB | Total |
|----------|---------|-----|-------|
| **Training** | 151 | 151 | **302** |
| **Test** | 50 | 50 | **100** |
| **Total** | 201 | 201 | **402** |

### Características de las Imágenes

- **Formato**: JPEG
- **Canales**: RGB (3 canales)
- **Dimensiones**: Variables (normalizadas a 224×224 para entrenamiento)
- **Balance de clases**: ✅ Perfectamente balanceado (50% cada clase)

### Estructura de Directorios

```
data/chestxrays/
├── train/
│   ├── healthy/    # 151 imágenes
│   └── tb/         # 151 imágenes
└── test/
    ├── healthy/    # 50 imágenes
    └── tb/         # 50 imágenes
```

### Propiedades Estadísticas

- **Aspect Ratio medio**: ~1.0 (imágenes cuadradas)
- **Tamaño promedio**: ~80-100 KB por imagen
- **Contraste**: Alto contraste entre tejido pulmonar y estructuras óseas
- **Textura**: TB presenta 8.3% menos energía total y mayor texturización en todas las orientaciones

---

## 🧠 Arquitectura y Modelos

### Estrategia de Modelado

El proyecto implementa un enfoque de **dos fases**:

#### 1. Modelo Baseline - CNN Simple

- **Arquitectura**: 3-4 capas convolucionales + pooling + fully connected
- **Propósito**: Establecer rendimiento base sin transfer learning
- **Parámetros**: ~100K-500K
- **Precisión esperada**: 60-75%

#### 2. Modelos Pre-entrenados - Transfer Learning

Se evaluaron múltiples arquitecturas estado del arte:

| Modelo | Parámetros | Estrategia Fine-tuning | Tiempo Entrenamiento |
|--------|-----------|------------------------|---------------------|
| **ResNet18** ⭐ | 11.7M | Layer3 + Layer4 + FC | ~15 min |
| **ResNet34** | 21.8M | Layer3 + Layer4 + FC | ~20 min |
| **DenseNet121** | 8.0M | DenseBlock4 + Classifier | ~25 min |
| **EfficientNet-B0** | 5.3M | Features[7:] + Classifier | ~18 min |
| **ViT-B/16** | 86.6M | Last 3 encoder layers + heads | ~57 min |
| **ConvNeXt-Base** | 88.6M | Features[6:] + Classifier | ~95 min |

### Preprocesamiento y Augmentación

#### Transformaciones de Entrenamiento

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])
```

#### Transformaciones de Test

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])
```

### Configuración de Entrenamiento

- **Loss Function**: CrossEntropyLoss (balance perfecto de clases)
- **Optimizer**: AdamW con learning rates diferenciados por capa
- **Scheduler**: ReduceLROnPlateau (patience=3-5)
- **Early Stopping**: patience=10-15 epochs
- **Validation Split**: 20% del train (~60 imágenes)
- **Batch Size**: 16-32 (según memoria GPU)
- **Epochs**: Hasta 50 con early stopping

### Tracking con MLflow

Todas las ejecuciones se registran automáticamente con:

- ✅ Hiperparámetros (backbone, dropout, learning rates)
- 📈 Métricas por época (train/val loss, accuracy)
- 🎯 Métricas finales de test (sensitivity, specificity, PPV, NPV, ROC-AUC)
- ⏱️ Tiempo de entrenamiento
- 💾 Modelos guardados con sus artefactos

---

## 🏆 Resultados

### Top 5 Modelos (Ordenados por Accuracy)

| Rank | Modelo | Accuracy | Sensitivity | Specificity | PPV | NPV | ROC-AUC | F1-Score |
|------|--------|----------|-------------|-------------|-----|-----|---------|----------|
| 🥇 1 | **ResNet18** | **91.67%** | **88.46%** | **94.12%** | 92.0% | 91.4% | **0.9785** | **0.9165** |
| 🥈 2 | ViT-B/16 | 90.00% | 80.77% | 97.06% | 95.5% | 86.8% | 0.9898 | 0.8989 |
| 🥉 3 | SimpleCNN | 90.00% | 84.62% | 94.12% | 91.7% | 88.9% | 0.9649 | 0.8989 |
| 4 | ConvNeXt-Base | 88.33% | 69.23% | 97.06% | 90.0% | 82.5% | 0.9853 | 0.8831 |
| 5 | DenseNet121 | 85.00% | 76.92% | 91.18% | 87.0% | 83.8% | 0.8495 | 0.8485 |

### Métricas Clave del Mejor Modelo (ResNet18)

#### Matriz de Confusión

|  | Predicho: Normal | Predicho: TB |
|---|-----------------|--------------|
| **Real: Normal** | 32 (TN) | 2 (FP) |
| **Real: TB** | 3 (FN) | 23 (TP) |

#### Interpretación Clínica

- ✅ **Sensibilidad 88.46%**: Detecta correctamente 23 de 26 casos de TB
- ✅ **Especificidad 94.12%**: Identifica correctamente 32 de 34 casos normales
- ✅ **PPV 92.0%**: Cuando predice TB, acierta en el 92% de los casos
- ✅ **NPV 91.4%**: Cuando predice Normal, acierta en el 91.4% de los casos
- ✅ **ROC-AUC 0.9785**: Excelente poder discriminativo (>0.95)

### Comparación con Objetivos Clínicos

| Métrica | Objetivo Mínimo | ResNet18 Obtenido | Estado |
|---------|----------------|-------------------|---------|
| Sensibilidad | ≥ 85% | 88.46% | ✅ Cumplido |
| Especificidad | ≥ 70% | 94.12% | ✅ Superado |
| NPV | ≥ 90% | 91.4% | ✅ Cumplido |
| ROC-AUC | ≥ 0.80 | 0.9785 | ✅ Superado |

### Visualizaciones

El proyecto genera automáticamente:

- 📊 **Curvas ROC** comparativas de todos los modelos
- 📈 **Curvas Precision-Recall** para análisis detallado
- 🎯 **Matrices de confusión** individuales
- 🖼️ **Predicciones visualizadas** con niveles de confianza
- 📉 **Gráficos de métricas** durante entrenamiento

---

## 🚀 Instalación

### Requisitos Previos

- Python 3.8 o superior
- GPU con CUDA (recomendado) o CPU
- 4GB de RAM mínimo (8GB recomendado)

### Paso 1: Clonar el Repositorio

```bash
git clone https://github.com/MattBuiles/Predicci-n-de-Tuberculosis-con-rayos-x.git
cd Predicci-n-de-Tuberculosis-con-rayos-x
```

### Paso 2: Crear Entorno Virtual

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Paso 3: Instalar Dependencias

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install mlflow scikit-learn matplotlib seaborn pandas numpy pillow
```

### Paso 4: Descomprimir Dataset

El archivo `data.zip` contiene el dataset completo. Se descomprime automáticamente al ejecutar el notebook, o manualmente:

```bash
# Windows
Expand-Archive -Path data.zip -DestinationPath .

# Linux/Mac
unzip data.zip
```

---

## 💻 Uso

### Opción 1: Jupyter Notebook (Recomendado)

1. Abrir `notebook.ipynb` en VS Code o Jupyter Lab
2. Ejecutar las celdas secuencialmente
3. Las métricas se registrarán automáticamente en MLflow

### Opción 2: Ejecutar Entrenamiento desde Script

```python
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

# Configurar dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Cargar datos
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder('data/chestxrays/train', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Cargar modelo (ejemplo: ResNet18)
from torchvision import models
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.to(device)

# Entrenar (ver notebook para código completo)
# ...
```

### Visualizar Experimentos con MLflow

```bash
mlflow ui
```

Abrir navegador en `http://localhost:5000` para ver dashboard interactivo.

---

## 📁 Estructura del Proyecto

```
Predicci-n-de-Tuberculosis-con-rayos-x/
│
├── data.zip                        # Dataset comprimido
├── data/                           # Dataset descomprimido (generado)
│   └── chestxrays/
│       ├── train/
│       │   ├── healthy/
│       │   └── tb/
│       └── test/
│           ├── healthy/
│           └── tb/
│
├── notebook.ipynb                  # Notebook principal con todo el proyecto
├── README.md                       # Este archivo
├── Informe Final de Proyecto.pdf  # Reporte técnico completo
├── Correcciones.pdf                # Documento de correcciones
│
├── mlruns/                         # Tracking de experimentos MLflow (generado)
│   └── ...
│
└── .git/                           # Control de versiones Git
```

---

## 📈 Métricas de Evaluación

### Definiciones Médicas

#### Sensibilidad (Recall para TB)

$$
\text{Sensibilidad} = \frac{TP}{TP + FN}
$$

**Interpretación**: Proporción de casos de TB correctamente identificados.
**Importancia**: **CRÍTICA** - Minimizar falsos negativos es prioritario en salud pública.

#### Especificidad

$$
\text{Especificidad} = \frac{TN}{TN + FP}
$$

**Interpretación**: Proporción de casos sanos correctamente identificados.
**Importancia**: Evitar alarmas falsas y tratamientos innecesarios.

#### Valor Predictivo Positivo (PPV / Precision)

$$
\text{PPV} = \frac{TP}{TP + FP}
$$

**Interpretación**: Cuando el modelo predice TB, ¿con qué frecuencia acierta?
**Uso clínico**: Confianza en diagnóstico positivo.

#### Valor Predictivo Negativo (NPV)

$$
\text{NPV} = \frac{TN}{TN + FN}
$$

**Interpretación**: Cuando el modelo predice Normal, ¿con qué frecuencia acierta?
**Uso clínico**: Confianza al descartar TB.

#### ROC-AUC (Area Under ROC Curve)

**Interpretación**: Capacidad del modelo para discriminar entre clases independientemente del threshold.
- AUC = 0.5: Clasificador aleatorio
- AUC > 0.8: Buen clasificador
- AUC > 0.9: Excelente clasificador

### Prioridades Clínicas

1. ⚠️ **Maximizar Sensibilidad** (>85%) - No perder casos de TB
2. ✅ **Mantener Especificidad** (>70%) - No saturar con falsos positivos
3. 🎯 **ROC-AUC alto** (>0.80) - Buen poder discriminativo global

---

## 🤝 Contribuciones

### Cómo Contribuir

1. Fork el repositorio
2. Crear una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abrir un Pull Request

### Áreas de Mejora

- 🔬 Implementar técnicas de explicabilidad (GradCAM, LIME)
- 📊 Agregar más datasets (NIH ChestX-ray14, CheXpert)
- 🌐 Desarrollar API REST para inferencia
- 📱 Crear aplicación móvil para deployment
- 🧪 Implementar validación cruzada (K-fold)
- 🎨 Mejorar visualizaciones con Plotly/Dash

---

## ⚠️ Limitaciones y Trabajo Futuro

### Limitaciones Actuales

1. **Dataset Pequeño**: 
   - Solo 302 imágenes de entrenamiento
   - Posible sesgo geográfico/demográfico
   - Falta validación externa

2. **Variabilidad Radiológica**:
   - Solo TB pulmonar (no extrapulmonar)
   - No considera comorbilidades (COVID-19, cáncer de pulmón)
   - Calidad de imagen variable (~10% con artefactos)

3. **Scope Clínico**:
   - No detecta estadios de TB
   - No identifica resistencia a medicamentos
   - Requiere confirmación con pruebas microbiológicas

### Trabajo Futuro

#### Corto Plazo (3-6 meses)

- [ ] Aumentar dataset con fuentes públicas (NIH, Stanford)
- [ ] Implementar ensembles (ResNet18 + ViT)
- [ ] Agregar explicabilidad con GradCAM
- [ ] Crear API REST con FastAPI

#### Mediano Plazo (6-12 meses)

- [ ] Validación prospectiva en hospitales
- [ ] Detección multi-clase (TB, Neumonía, COVID-19, Normal)
- [ ] Optimización para dispositivos móviles (TensorFlow Lite)
- [ ] Integración con PACS (Picture Archiving and Communication System)

#### Largo Plazo (12+ meses)

- [ ] Certificación médica (FDA/CE)
- [ ] Estudios clínicos multicéntricos
- [ ] Deployment en países endémicos
- [ ] Modelo de detección de resistencia a drogas

---

## 📚 Referencias

### Científicas

1. World Health Organization. (2024). *Global Tuberculosis Report 2024*. [Link](https://www.who.int/teams/global-programme-on-tuberculosis-and-lung-health/tb-reports/global-tuberculosis-report-2024)

2. Hwang, E. J., et al. (2019). "Development and Validation of a Deep Learning-Based Automated Detection Algorithm for Major Thoracic Diseases on Chest Radiographs." *JAMA Network Open*, 2(3).

3. Rajpurkar, P., et al. (2017). "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning." *arXiv preprint arXiv:1711.05225*.

### Técnicas

4. He, K., et al. (2016). "Deep Residual Learning for Image Recognition." *CVPR*.

5. Dosovitskiy, A., et al. (2021). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." *ICLR*.

6. Tan, M., & Le, Q. (2019). "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." *ICML*.

### Datasets

7. Jaeger, S., et al. (2014). "Two public chest X-ray datasets for computer-aided screening of pulmonary diseases." *Quantitative Imaging in Medicine and Surgery*, 4(6), 475.

---

## 📄 Licencia

Este proyecto es de código abierto bajo la **Licencia MIT**.

```
MIT License

Copyright (c) 2025 MattBuiles

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 🙏 Agradecimientos

- Dataset cortesía del **Sakha-TB dataset**
- Modelos pre-entrenados de **PyTorch** y **torchvision**
- Comunidad de **MLflow** por herramientas de tracking
- **WHO** por datos epidemiológicos de tuberculosis

### 👥 Colaboradores del Proyecto

Este proyecto fue desarrollado en colaboración con:

- **MattBuiles** 
- **Samuel Castaño Mira** 
- **Juan Pablo Mejía** 

---

## 📧 Contacto

**Equipo de Desarrollo**:
- **MattBuiles** - [@MattBuiles](https://github.com/MattBuiles)
- **Samuel Castaño Mira**
- **Juan Pablo Mejía**

**Repositorio**: [Predicci-n-de-Tuberculosis-con-rayos-x](https://github.com/MattBuiles/Predicci-n-de-Tuberculosis-con-rayos-x)

---

## ⚠️ Disclaimer

**⚕️ USO EXCLUSIVO PARA INVESTIGACIÓN Y EDUCACIÓN**

Este proyecto es un prototipo académico y **NO debe utilizarse para diagnóstico médico real** sin:

1. Validación clínica exhaustiva
2. Aprobación de autoridades regulatorias (FDA, EMA, INVIMA, etc.)
3. Supervisión de profesionales de la salud certificados
4. Consentimiento informado de pacientes

El modelo puede cometer errores que, en contextos reales, podrían tener consecuencias graves. Siempre consulte a un médico especialista para diagnósticos definitivos.

---

<div align="center">

**🫁 Construido con ❤️ para mejorar el diagnóstico de Tuberculosis**

⭐ Si este proyecto te resultó útil, considera darle una estrella en GitHub

</div>