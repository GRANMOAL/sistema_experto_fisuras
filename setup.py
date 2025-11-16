"""
Script de configuración inicial del Sistema Experto de Predicción de Fisuras
Autor: Sistema Experto de IA

Este script prepara el entorno y estructura de directorios necesaria.
"""

import os
import sys
from pathlib import Path
import subprocess
import shutil

# Colores para terminal
class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def print_header(text):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text.center(80)}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*80}{Colors.ENDC}\n")


def print_success(text):
    print(f"{Colors.OKGREEN}✓ {text}{Colors.ENDC}")


def print_info(text):
    print(f"{Colors.OKBLUE}→ {text}{Colors.ENDC}")


def print_warning(text):
    print(f"{Colors.WARNING}⚠ {text}{Colors.ENDC}")


def print_error(text):
    print(f"{Colors.FAIL}✗ {text}{Colors.ENDC}")


def create_directory_structure():
    """Crear estructura de directorios del proyecto"""
    print_header("CREANDO ESTRUCTURA DE DIRECTORIOS")
    
    BASE_DIR = Path.cwd()
    
    directories = [
        'data/raw/images/deslizamiento',
        'data/raw/images/pandeo',
        'data/processed',
        'models/image_model',
        'models/tabular_model',
        'models/fusion_model',
        'models/encoders',
        'results',
        'src/preprocessing',
        'src/models',
        'src/training',
        'src/inference',
        'notebooks',
        'static/uploads',
        'templates',
        'logs'
    ]
    
    for directory in directories:
        dir_path = BASE_DIR / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print_success(f"Directorio creado: {directory}")
    
    # Crear archivos __init__.py
    init_dirs = [
        'src',
        'src/preprocessing',
        'src/models',
        'src/training',
        'src/inference'
    ]
    
    for init_dir in init_dirs:
        init_file = BASE_DIR / init_dir / '__init__.py'
        init_file.touch()
        print_success(f"Archivo __init__.py creado en: {init_dir}")
    
    print_success("\n✓ Estructura de directorios creada exitosamente")


def check_python_version():
    """Verificar versión de Python"""
    print_header("VERIFICANDO VERSIÓN DE PYTHON")
    
    version = sys.version_info
    print_info(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print_error("Se requiere Python 3.8 o superior")
        return False
    
    print_success("Versión de Python compatible")
    return True


def install_requirements():
    """Instalar dependencias"""
    print_header("INSTALANDO DEPENDENCIAS")
    
    requirements = """flask
flask-cors
tensorflow
xgboost
scikit-learn
pandas
numpy
opencv-python
Pillow
shap
imbalanced-learn
joblib
python-dotenv
gunicorn
matplotlib
seaborn
"""
    
    req_file = Path('requirements.txt')
    req_file.write_text(requirements)
    print_success("Archivo requirements.txt creado")
    
    print_info("Instalando paquetes (esto puede tomar varios minutos)...")
    
    try:
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
        ])
        print_success("Todas las dependencias instaladas correctamente")
        return True
    except subprocess.CalledProcessError:
        print_error("Error al instalar dependencias")
        print_warning("Intente ejecutar manualmente: pip install -r requirements.txt")
        return False


def create_env_file():
    """Crear archivo .env de configuración"""
    print_header("CREANDO ARCHIVO DE CONFIGURACIÓN")
    
    env_content = """# Configuración del Sistema Experto de Fisuras

# Rutas
DATA_DIR=data
MODELS_DIR=models
RESULTS_DIR=results

# Configuración de entrenamiento
IMAGE_SIZE=224
BATCH_SIZE=16
AUGMENTATION_FACTOR=10
TEST_SIZE=0.2
RANDOM_STATE=42

# API Flask
FLASK_APP=app.py
FLASK_ENV=development
FLASK_DEBUG=1
HOST=0.0.0.0
PORT=5000

# Configuración de modelos
MAX_IMAGE_SIZE_MB=10
ALLOWED_EXTENSIONS=jpg,jpeg,png

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/app.log
"""
    
    env_file = Path('.env')
    env_file.write_text(env_content)
    print_success("Archivo .env creado")


def create_readme():
    """Crear archivo README.md"""
    print_header("CREANDO DOCUMENTACIÓN")
    
    readme_content = """# Sistema Experto de Predicción de Fisuras

Sistema de inteligencia artificial para clasificar fisuras estructurales en dos categorías:
- **Deslizamiento (Shear/Sliding)**
- **Pandeo por Compresión (Buckling/Compression)**

## 🎯 Características

- **Modelo Híbrido**: Combina CNN (EfficientNetB0) + XGBoost + Meta-Clasificador
- **Transfer Learning**: Aprovecha pesos preentrenados de ImageNet
- **Data Augmentation**: Aumenta dataset 10x para mejorar generalización
- **Explicabilidad**: Feature importance y métricas de confianza
- **API REST**: Interfaz Flask para integración

## 📋 Requisitos

- Python 3.8+
- 4GB RAM mínimo (8GB recomendado)
- GPU opcional (acelera entrenamiento)

## 🚀 Instalación

```bash
# 1. Clonar repositorio
git clone <url-repositorio>
cd crack-expert-system

# 2. Ejecutar setup
python setup.py

# 3. Colocar datos
# - CSV en: data/raw/fisuras_deslizamiento_pandeo.csv
# - Imágenes en: data/raw/images/deslizamiento/ y data/raw/images/pandeo/
```

## 🏋️ Entrenamiento

```bash
python src/training/train_pipeline.py
```

El entrenamiento toma aproximadamente:
- CPU: 2-4 horas
- GPU: 30-60 minutos

## 🔮 Inferencia

```python
from src.inference.predictor import CrackPredictor

predictor = CrackPredictor()

result = predictor.predict(
    image_path="path/to/crack.jpg",
    tabular_data={
        'length_mm': 1500,
        'width_mm': 8.5,
        'depth_pct_of_thickness': 65,
        # ... más características
    }
)

print(result['prediction']['label'])
print(f"Confianza: {result['prediction']['confidence']:.2%}")
```

## 🌐 API Flask

```bash
# Iniciar servidor
python app.py

# Hacer predicción
curl -X POST http://localhost:5000/predict \
  -F "image=@crack.jpg" \
  -F "length_mm=1500" \
  -F "width_mm=8.5" \
  # ... más parámetros
```

## 📊 Estructura del Proyecto

```
crack-expert-system/
├── data/                    # Datos
│   ├── raw/                # Datos originales
│   └── processed/          # Datos procesados
├── models/                 # Modelos entrenados
│   ├── image_model/       # CNN
│   ├── tabular_model/     # XGBoost
│   ├── fusion_model/      # Meta-clasificador
│   └── encoders/          # Preprocesadores
├── src/                    # Código fuente
│   ├── preprocessing/     # Preprocesamiento
│   ├── models/           # Definiciones de modelos
│   ├── training/         # Pipeline de entrenamiento
│   └── inference/        # Predicción
├── notebooks/             # Jupyter notebooks
├── results/              # Resultados y métricas
├── app.py               # API Flask
└── requirements.txt     # Dependencias
```

## 📈 Resultados Esperados

Con 200 ejemplos + data augmentation:
- **Accuracy**: ~85-92%
- **F1-Score**: ~0.85-0.90
- **ROC-AUC**: ~0.90-0.95

## 🛠️ Desarrollo

### Agregar nuevas características

1. Modificar `src/preprocessing/tabular_preprocessing.py`
2. Re-entrenar modelo: `python src/training/train_pipeline.py`

### Cambiar arquitectura CNN

1. Editar `src/models/image_model.py`
2. Ajustar hiperparámetros en `train_pipeline.py`

## 📝 Licencia

MIT License

## 👥 Autores

Sistema Experto de IA
"""
    
    readme_file = Path('README.md')
    readme_file.write_text(readme_content)
    print_success("README.md creado")


def create_gitignore():
    """Crear archivo .gitignore"""
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Jupyter Notebook
.ipynb_checkpoints

# Environment
.env
.venv

# IDEs
.vscode/
.idea/
*.swp
*.swo

# Datos
data/raw/images/
data/processed/
*.csv

# Modelos
models/
*.h5
*.pkl

# Resultados
results/
logs/
*.log

# OS
.DS_Store
Thumbs.db
"""
    
    gitignore_file = Path('.gitignore')
    gitignore_file.write_text(gitignore_content)
    print_success(".gitignore creado")


def check_data_files():
    """Verificar si existen archivos de datos"""
    print_header("VERIFICANDO DATOS")
    
    csv_path = Path('data/raw/fisuras_deslizamiento_pandeo.csv')
    images_dir = Path('data/raw/images')
    
    if csv_path.exists():
        print_success(f"CSV encontrado: {csv_path}")
    else:
        print_warning(f"CSV no encontrado: {csv_path}")
        print_info("Por favor, coloque el archivo CSV en esa ubicación")
    
    if images_dir.exists():
        desliz_images = list((images_dir / 'deslizamiento').glob('*'))
        pandeo_images = list((images_dir / 'pandeo').glob('*'))
        
        print_success(f"Directorio de imágenes encontrado")
        print_info(f"  - Deslizamiento: {len(desliz_images)} imágenes")
        print_info(f"  - Pandeo: {len(pandeo_images)} imágenes")
        
        if len(desliz_images) == 0 and len(pandeo_images) == 0:
            print_warning("No se encontraron imágenes")
            print_info("Coloque las imágenes en:")
            print_info("  - data/raw/images/deslizamiento/")
            print_info("  - data/raw/images/pandeo/")
    else:
        print_warning("Directorio de imágenes no encontrado")


def print_next_steps():
    """Imprimir próximos pasos"""
    print_header("PRÓXIMOS PASOS")
    
    steps = [
        "1. Colocar datos:",
        "   - CSV: data/raw/fisuras_deslizamiento_pandeo.csv",
        "   - Imágenes en: data/raw/images/deslizamiento/ y data/raw/images/pandeo/",
        "",
        "2. Entrenar modelo:",
        "   python src/training/train_pipeline.py",
        "",
        "3. Probar inferencia:",
        "   python src/inference/predictor.py",
        "",
        "4. Iniciar API:",
        "   python app.py",
        "",
        "5. Abrir en navegador:",
        "   http://localhost:5000"
    ]
    
    for step in steps:
        if step.startswith(('1.', '2.', '3.', '4.', '5.')):
            print(f"\n{Colors.OKCYAN}{Colors.BOLD}{step}{Colors.ENDC}")
        else:
            print(f"   {step}")


def main():
    """Función principal de setup"""
    print(f"""
    {Colors.HEADER}{Colors.BOLD}
    ╔════════════════════════════════════════════════════════════════════════╗
    ║                                                                        ║
    ║         SISTEMA EXPERTO DE PREDICCIÓN DE FISURAS                      ║
    ║         Setup e Instalación v1.0                                      ║
    ║                                                                        ║
    ║         CNN + XGBoost + Fusión                                        ║
    ║                                                                        ║
    ╚════════════════════════════════════════════════════════════════════════╝
    {Colors.ENDC}
    """)
    
    # Verificar Python
    if not check_python_version():
        sys.exit(1)
    
    # Crear estructura
    create_directory_structure()
    
    # Instalar dependencias
    print_info("\n¿Desea instalar las dependencias ahora? (s/n): ")
    response = input().strip().lower()
    
    if response == 's':
        install_requirements()
    else:
        print_warning("Recuerde instalar dependencias manualmente:")
        print_info("  pip install -r requirements.txt")
    
    # Crear archivos de configuración
    create_env_file()
    create_readme()
    create_gitignore()
    
    # Verificar datos
    check_data_files()
    
    # Próximos pasos
    print_next_steps()
    
    print_header("SETUP COMPLETADO")
    print_success("El sistema está listo para usar")
    print_info("Para más información, consulte README.md")


if __name__ == "__main__":
    main()