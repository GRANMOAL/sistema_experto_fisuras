"""
API Flask para el Sistema Experto de Predicción de Fisuras

Esta API proporciona endpoints REST para:
- Predicción de fisuras (individual y por lotes)
- Explicabilidad de predicciones
- Métricas del modelo
- Gestión de historial
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import json
import traceback
from functools import wraps
import logging
from logging.handlers import RotatingFileHandler

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge
import pandas as pd
import numpy as np
from PIL import Image
import io

# Importar módulo de predicción
sys.path.append(str(Path(__file__).parent))
from src.inference.predictor import CrackPredictor

# Configuración
BASE_DIR = Path(__file__).parent
UPLOAD_FOLDER = BASE_DIR / 'static' / 'uploads'
RESULTS_DIR = BASE_DIR / 'results'
LOGS_DIR = BASE_DIR / 'logs'
MODELS_DIR = BASE_DIR / 'models'

# Crear directorios si no existen
for directory in [UPLOAD_FOLDER, RESULTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Configuración de Flask
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB máximo
app.config['ALLOWED_EXTENSIONS'] = {'jpg', 'jpeg', 'png'}
app.config['JSON_AS_ASCII'] = False
app.config['JSON_SORT_KEYS'] = False

# Habilitar CORS
CORS(app)

# Configurar logging
log_file = LOGS_DIR / 'app.log'
file_handler = RotatingFileHandler(log_file, maxBytes=10485760, backupCount=10)
file_handler.setFormatter(logging.Formatter(
    '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
))
file_handler.setLevel(logging.INFO)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

app.logger.addHandler(file_handler)
app.logger.addHandler(console_handler)
app.logger.setLevel(logging.INFO)

app.logger.info('Sistema Experto de Fisuras - API iniciada')

# Inicializar predictor (carga modelos al inicio)
try:
    predictor = CrackPredictor()
    app.logger.info('Modelos cargados exitosamente')
except Exception as e:
    app.logger.error(f'Error al cargar modelos: {str(e)}')
    predictor = None

# Historial de predicciones en memoria (opcional: mover a BD)
prediction_history = []


# ============================================================================
# UTILIDADES
# ============================================================================

def allowed_file(filename):
    """Verificar si la extensión del archivo es permitida"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def save_prediction_to_history(prediction_data):
    """Guardar predicción en historial"""
    prediction_data['timestamp'] = datetime.now().isoformat()
    prediction_data['id'] = len(prediction_history) + 1
    prediction_history.append(prediction_data)
    
    # Guardar en archivo JSON
    history_file = RESULTS_DIR / 'prediction_history.json'
    with open(history_file, 'w', encoding='utf-8') as f:
        json.dump(prediction_history, f, indent=2, ensure_ascii=False)


def require_predictor(f):
    """Decorador para verificar que el predictor esté cargado"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if predictor is None:
            return jsonify({
                'error': 'Modelos no disponibles',
                'message': 'Los modelos no se han cargado correctamente. Verifique los logs.'
            }), 503
        return f(*args, **kwargs)
    return decorated_function


def parse_tabular_data(form_data):
    """Parsear datos tabulares del formulario"""
    try:
        tabular_data = {
            # Características numéricas
            'length_mm': float(form_data.get('length_mm', 0)),
            'width_mm': float(form_data.get('width_mm', 0)),
            'depth_pct_of_thickness': float(form_data.get('depth_pct_of_thickness', 0)),
            'orientation_deg': float(form_data.get('orientation_deg', 0)),
            'lateral_displacement_mm': float(form_data.get('lateral_displacement_mm', 0)),
            'age_years': int(form_data.get('age_years', 0)),
            'distance_to_nearest_joint_mm': float(form_data.get('distance_to_nearest_joint_mm', 0)),
            
            # Características categóricas
            'surface_type': form_data.get('surface_type', 'unknown'),
            'material': form_data.get('material', 'unknown'),
            'location_context': form_data.get('location_context', 'unknown'),
            'pattern': form_data.get('pattern', 'unknown'),
            'load_condition': form_data.get('load_condition', 'unknown'),
            'moisture_level': form_data.get('moisture_level', 'unknown'),
            
            # Características booleanas
            'reinforcement_present': form_data.get('reinforcement_present', 'false').lower() == 'true',
            'visible_rebar_corrosion': form_data.get('visible_rebar_corrosion', 'false').lower() == 'true',
            'staining_present': form_data.get('staining_present', 'false').lower() == 'true',
            'spalling_present': form_data.get('spalling_present', 'false').lower() == 'true',
            
            # Factores ambientales
            'environmental_factors': form_data.get('environmental_factors', 'Ninguno')
        }
        
        return tabular_data
    except (ValueError, TypeError) as e:
        raise ValueError(f"Error parseando datos tabulares: {str(e)}")


# ============================================================================
# RUTAS - PÁGINAS HTML
# ============================================================================

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')


@app.route('/docs')
def docs():
    """Documentación de la API"""
    return render_template('docs.html')


@app.route('/history')
def history():
    """Historial de predicciones"""
    return render_template('history.html')


# ============================================================================
# RUTAS - API ENDPOINTS
# ============================================================================

@app.route('/api/health', methods=['GET'])
def health_check():
    """
    Verificar estado de la API y modelos
    
    Returns:
        JSON con estado del sistema
    """
    models_status = {
        'image_model': predictor.image_model is not None if predictor else False,
        'tabular_model': predictor.tabular_model is not None if predictor else False,
        'fusion_model': predictor.fusion_model is not None if predictor else False
    }
    
    all_loaded = all(models_status.values())
    
    return jsonify({
        'status': 'healthy' if all_loaded else 'degraded',
        'timestamp': datetime.now().isoformat(),
        'models': models_status,
        'predictions_made': len(prediction_history)
    }), 200 if all_loaded else 503


@app.route('/api/predict', methods=['POST'])
@require_predictor
def predict():
    """
    Realizar predicción de fisura
    
    Request:
        - image: archivo de imagen (multipart/form-data)
        - length_mm: longitud de fisura (float)
        - width_mm: ancho de fisura (float)
        - depth_pct_of_thickness: profundidad porcentual (float)
        - ... más parámetros tabulares
    
    Returns:
        JSON con predicción y probabilidades
    """
    try:
        # Verificar imagen
        if 'image' not in request.files:
            return jsonify({'error': 'No se proporcionó imagen'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'error': 'Nombre de archivo vacío'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'error': 'Formato de imagen no permitido',
                'allowed_formats': list(app.config['ALLOWED_EXTENSIONS'])
            }), 400
        
        # Guardar imagen temporalmente
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = Path(app.config['UPLOAD_FOLDER']) / filename
        
        file.save(str(filepath))
        app.logger.info(f'Imagen guardada: {filename}')
        
        # Parsear datos tabulares
        try:
            tabular_data = parse_tabular_data(request.form)
        except ValueError as e:
            filepath.unlink()  # Eliminar imagen si hay error
            return jsonify({'error': str(e)}), 400
        
        # Realizar predicción
        try:
            result = predictor.predict(str(filepath), tabular_data)
            
            # Agregar metadata
            result['metadata']['image_filename'] = filename
            result['metadata']['image_url'] = f"/static/uploads/{filename}"
            result['metadata']['timestamp'] = datetime.now().isoformat()
            
            # Guardar en historial
            save_prediction_to_history({
                'filename': filename,
                'prediction': result['prediction'],
                'tabular_data': tabular_data
            })
            
            app.logger.info(f'Predicción exitosa: {result["prediction"]["label"]} '
                          f'(confianza: {result["prediction"]["confidence"]:.2%})')
            
            return jsonify(result), 200
            
        except Exception as e:
            app.logger.error(f'Error en predicción: {str(e)}')
            filepath.unlink()  # Eliminar imagen si hay error
            return jsonify({
                'error': 'Error realizando predicción',
                'details': str(e)
            }), 500
    
    except RequestEntityTooLarge:
        return jsonify({
            'error': 'Archivo demasiado grande',
            'max_size_mb': app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024)
        }), 413
    
    except Exception as e:
        app.logger.error(f'Error inesperado: {str(e)}\n{traceback.format_exc()}')
        return jsonify({
            'error': 'Error interno del servidor',
            'details': str(e)
        }), 500


@app.route('/api/predict/batch', methods=['POST'])
@require_predictor
def predict_batch():
    """
    Realizar predicciones por lotes
    
    Request:
        - images: múltiples archivos de imagen
        - data: JSON con array de datos tabulares (debe coincidir con número de imágenes)
    
    Returns:
        JSON con array de predicciones
    """
    try:
        # Verificar imágenes
        if 'images' not in request.files:
            return jsonify({'error': 'No se proporcionaron imágenes'}), 400
        
        files = request.files.getlist('images')
        
        if len(files) == 0:
            return jsonify({'error': 'Lista de imágenes vacía'}), 400
        
        # Verificar datos tabulares
        try:
            tabular_data_list = json.loads(request.form.get('data', '[]'))
        except json.JSONDecodeError:
            return jsonify({'error': 'JSON de datos tabulares inválido'}), 400
        
        if len(files) != len(tabular_data_list):
            return jsonify({
                'error': 'Número de imágenes y datos tabulares no coinciden',
                'images': len(files),
                'tabular_data': len(tabular_data_list)
            }), 400
        
        # Procesar cada predicción
        results = []
        saved_files = []
        
        for idx, (file, tabular_data) in enumerate(zip(files, tabular_data_list)):
            try:
                if not allowed_file(file.filename):
                    results.append({
                        'index': idx,
                        'filename': file.filename,
                        'error': 'Formato no permitido'
                    })
                    continue
                
                # Guardar imagen
                filename = secure_filename(file.filename)
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"{timestamp}_{idx}_{filename}"
                filepath = Path(app.config['UPLOAD_FOLDER']) / filename
                file.save(str(filepath))
                saved_files.append(filepath)
                
                # Predecir
                result = predictor.predict(str(filepath), tabular_data)
                result['index'] = idx
                result['filename'] = filename
                results.append(result)
                
            except Exception as e:
                results.append({
                    'index': idx,
                    'filename': file.filename,
                    'error': str(e)
                })
        
        app.logger.info(f'Predicción por lotes completada: {len(results)} predicciones')
        
        return jsonify({
            'total': len(results),
            'successful': sum(1 for r in results if 'error' not in r),
            'failed': sum(1 for r in results if 'error' in r),
            'results': results
        }), 200
    
    except Exception as e:
        app.logger.error(f'Error en predicción por lotes: {str(e)}')
        return jsonify({
            'error': 'Error en predicción por lotes',
            'details': str(e)
        }), 500


@app.route('/api/explain', methods=['POST'])
@require_predictor
def explain():
    """
    Obtener explicación detallada de una predicción
    
    Request:
        Similar a /api/predict
    
    Returns:
        JSON con predicción + explicación + recomendaciones
    """
    try:
        # Verificar imagen
        if 'image' not in request.files:
            return jsonify({'error': 'No se proporcionó imagen'}), 400
        
        file = request.files['image']
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Formato de imagen no permitido'}), 400
        
        # Guardar imagen temporalmente
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_explain_{filename}"
        filepath = Path(app.config['UPLOAD_FOLDER']) / filename
        file.save(str(filepath))
        
        # Parsear datos tabulares
        try:
            tabular_data = parse_tabular_data(request.form)
        except ValueError as e:
            filepath.unlink()
            return jsonify({'error': str(e)}), 400
        
        # Obtener explicación
        explanation = predictor.explain_prediction(str(filepath), tabular_data)
        
        app.logger.info(f'Explicación generada para: {filename}')
        
        return jsonify(explanation), 200
    
    except Exception as e:
        app.logger.error(f'Error generando explicación: {str(e)}')
        return jsonify({
            'error': 'Error generando explicación',
            'details': str(e)
        }), 500


@app.route('/api/history', methods=['GET'])
def get_history():
    """
    Obtener historial de predicciones
    
    Query params:
        - limit: número máximo de resultados (default: 50)
        - offset: desplazamiento para paginación (default: 0)
    
    Returns:
        JSON con historial de predicciones
    """
    limit = int(request.args.get('limit', 50))
    offset = int(request.args.get('offset', 0))
    
    total = len(prediction_history)
    results = prediction_history[offset:offset+limit]
    
    return jsonify({
        'total': total,
        'limit': limit,
        'offset': offset,
        'results': results
    }), 200


@app.route('/api/history/<int:prediction_id>', methods=['GET'])
def get_prediction_by_id(prediction_id):
    """
    Obtener predicción específica por ID
    
    Args:
        prediction_id: ID de la predicción
    
    Returns:
        JSON con predicción
    """
    prediction = next((p for p in prediction_history if p.get('id') == prediction_id), None)
    
    if prediction is None:
        return jsonify({'error': 'Predicción no encontrada'}), 404
    
    return jsonify(prediction), 200


@app.route('/api/history/clear', methods=['DELETE'])
def clear_history():
    """
    Limpiar historial de predicciones
    
    Returns:
        JSON con confirmación
    """
    global prediction_history
    count = len(prediction_history)
    prediction_history = []
    
    # Limpiar archivo
    history_file = RESULTS_DIR / 'prediction_history.json'
    if history_file.exists():
        history_file.unlink()
    
    app.logger.info(f'Historial limpiado: {count} predicciones eliminadas')
    
    return jsonify({
        'message': 'Historial limpiado exitosamente',
        'deleted_count': count
    }), 200


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """
    Obtener métricas del modelo
    
    Returns:
        JSON con métricas de entrenamiento
    """
    try:
        metrics_file = RESULTS_DIR / 'metrics_summary.json'
        
        if not metrics_file.exists():
            return jsonify({
                'error': 'Métricas no disponibles',
                'message': 'El modelo no ha sido entrenado o las métricas no se han generado'
            }), 404
        
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        
        return jsonify(metrics), 200
    
    except Exception as e:
        return jsonify({
            'error': 'Error obteniendo métricas',
            'details': str(e)
        }), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """
    Obtener estadísticas de uso de la API
    
    Returns:
        JSON con estadísticas
    """
    if len(prediction_history) == 0:
        return jsonify({
            'total_predictions': 0,
            'message': 'No hay predicciones en el historial'
        }), 200
    
    # Calcular estadísticas
    predictions_by_class = {}
    avg_confidence = 0
    
    for pred in prediction_history:
        label = pred.get('prediction', {}).get('label', 'unknown')
        predictions_by_class[label] = predictions_by_class.get(label, 0) + 1
        avg_confidence += pred.get('prediction', {}).get('confidence', 0)
    
    avg_confidence /= len(prediction_history)
    
    # Predicciones por día
    predictions_by_date = {}
    for pred in prediction_history:
        date = pred.get('timestamp', '')[:10]  # YYYY-MM-DD
        predictions_by_date[date] = predictions_by_date.get(date, 0) + 1
    
    stats = {
        'total_predictions': len(prediction_history),
        'predictions_by_class': predictions_by_class,
        'average_confidence': round(avg_confidence, 4),
        'predictions_by_date': predictions_by_date,
        'most_recent': prediction_history[-1] if prediction_history else None
    }
    
    return jsonify(stats), 200


@app.route('/api/config', methods=['GET'])
def get_config():
    """
    Obtener configuración de la API
    
    Returns:
        JSON con configuración
    """
    config = {
        'max_file_size_mb': app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024),
        'allowed_extensions': list(app.config['ALLOWED_EXTENSIONS']),
        'models_loaded': predictor is not None,
        'version': '1.0.0',
        'features': {
            'batch_prediction': True,
            'explanation': True,
            'history': True,
            'metrics': True
        }
    }
    
    return jsonify(config), 200


# ============================================================================
# RUTAS - ARCHIVOS ESTÁTICOS
# ============================================================================

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    """Servir archivos subidos"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/results/<filename>')
def result_file(filename):
    """Servir archivos de resultados"""
    return send_from_directory(RESULTS_DIR, filename)


# ============================================================================
# MANEJO DE ERRORES
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint no encontrado'}), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({'error': 'Método HTTP no permitido'}), 405


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({
        'error': 'Archivo demasiado grande',
        'max_size_mb': app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024)
    }), 413


@app.errorhandler(500)
def internal_server_error(error):
    app.logger.error(f'Error 500: {str(error)}')
    return jsonify({'error': 'Error interno del servidor'}), 500


# ============================================================================
# INICIALIZACIÓN
# ============================================================================

if __name__ == '__main__':
    # Cargar configuración desde .env si existe
    from dotenv import load_dotenv
    load_dotenv()
    
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', '1') == '1'
    
    print(f"""
    ╔════════════════════════════════════════════════════════════════════════╗
    ║                                                                        ║
    ║         SISTEMA EXPERTO DE PREDICCIÓN DE FISURAS                      ║
    ║         API REST - Flask                                              ║
    ║                                                                        ║
    ╚════════════════════════════════════════════════════════════════════════╝
    
    🚀 Servidor iniciando en: http://{host}:{port}
    
    📡 Endpoints disponibles:
    
    GET  /                      - Página principal
    GET  /docs                  - Documentación
    GET  /history               - Historial de predicciones
    
    GET  /api/health            - Estado del sistema
    POST /api/predict           - Predicción individual
    POST /api/predict/batch     - Predicción por lotes
    POST /api/explain           - Explicación detallada
    
    GET  /api/history           - Historial (JSON)
    GET  /api/history/<id>      - Predicción específica
    DELETE /api/history/clear   - Limpiar historial
    
    GET  /api/metrics           - Métricas del modelo
    GET  /api/stats             - Estadísticas de uso
    GET  /api/config            - Configuración de la API
    
    📝 Logs: {LOGS_DIR / 'app.log'}
    💾 Uploads: {UPLOAD_FOLDER}
    📊 Resultados: {RESULTS_DIR}
    
    ⏸  Presiona CTRL+C para detener el servidor
    """)
    
    app.run(host=host, port=port, debug=debug)