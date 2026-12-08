import sqlite3
import pandas as pd
import json
import os
import time
import logging
from datetime import datetime
from typing import Optional, Dict, Any
from contextlib import contextmanager

logger = logging.getLogger(__name__)

# ============================================================
# КОНФИГУРАЦИЯ УДАЛЁННОГО ПОДКЛЮЧЕНИЯ
# Загружается из переменных окружения или из db_config.json
# ============================================================

def _load_db_config() -> Dict[str, Any]:
    """Загружает конфигурацию подключения к БД."""
    config = {
        'use_remote': False,
        'db_path': 'pellets_data.db',
        # SSH-туннель
        'ssh_host': os.environ.get('DB_SSH_HOST', ''),
        'ssh_port': int(os.environ.get('DB_SSH_PORT', '22')),
        'ssh_user': os.environ.get('DB_SSH_USER', ''),
        'ssh_password': os.environ.get('DB_SSH_PASSWORD', ''),
        'ssh_key_path': os.environ.get('DB_SSH_KEY_PATH', ''),
        'ssh_key_password': os.environ.get('DB_SSH_KEY_PASSWORD', ''),
        # Удалённая БД
        'remote_db_path': os.environ.get('DB_REMOTE_PATH', ''),
        # Синхронизация
        'auto_sync': True,
        'sync_interval': 300,  # 5 минут
    }
    
    # Загрузка из файла конфигурации (если существует)
    config_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'db_config.json')
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                file_config = json.load(f)
                config.update(file_config)
        except Exception as e:
            logger.warning(f"Не удалось загрузить config из {config_file}: {e}")
    
    return config

# Глобальная конфигурация
_db_config = _load_db_config()
_remote_sync = None
_tunnel = None


class DatabaseConnection:
    """
    Менеджер подключений к базе данных с поддержкой SSH-туннеля.
    
    Поддерживает:
    - Локальное подключение к SQLite
    - Удалённое подключение через SSH-туннель (с синхронизацией файла)
    - Автоматическую синхронизацию при изменении данных
    
    Пример использования:
        # Локальная БД
        with DatabaseConnection() as conn:
            df = conn.query("SELECT * FROM components")
        
        # Удалённая БД через SSH
        with DatabaseConnection(use_remote=True, ssh_host='server.com', ...) as conn:
            df = conn.query("SELECT * FROM components")
    """
    
    def __init__(
        self,
        db_path: Optional[str] = None,
        use_remote: Optional[bool] = None,
        ssh_host: Optional[str] = None,
        ssh_port: Optional[int] = None,
        ssh_user: Optional[str] = None,
        ssh_password: Optional[str] = None,
        ssh_key_path: Optional[str] = None,
        remote_db_path: Optional[str] = None,
        auto_sync: Optional[bool] = None
    ):
        
        self.config = _db_config.copy()
        
        # Переопределение из параметров
        if db_path:
            self.config['db_path'] = db_path
        if use_remote is not None:
            self.config['use_remote'] = use_remote
        if ssh_host:
            self.config['ssh_host'] = ssh_host
        if ssh_port:
            self.config['ssh_port'] = ssh_port
        if ssh_user:
            self.config['ssh_user'] = ssh_user
        if ssh_password:
            self.config['ssh_password'] = ssh_password
        if ssh_key_path:
            self.config['ssh_key_path'] = ssh_key_path
        if remote_db_path:
            self.config['remote_db_path'] = remote_db_path
        if auto_sync is not None:
            self.config['auto_sync'] = auto_sync
        
        self._local_db_path = self.config['db_path']
        self._sync = None
        self._modified = False
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
    
    def connect(self) -> Dict[str, Any]:
        """
        Устанавливает подключение к БД.
        
        Returns:
            Dict с результатом подключения
        """
        if self.config['use_remote'] and self.config['remote_db_path']:
            return self._connect_remote()
        else:
            return self._connect_local()
    
    def _connect_local(self) -> Dict[str, Any]:
        """Подключение к локальной БД."""
        if not os.path.exists(self._local_db_path):
            logger.info(f"Создание новой БД: {self._local_db_path}")
            init_db(self._local_db_path)
        
        return {
            'success': True,
            'mode': 'local',
            'db_path': self._local_db_path,
            'message': f'Подключено к локальной БД: {self._local_db_path}'
        }
    
    def _connect_remote(self) -> Dict[str, Any]:
        """Подключение к удалённой БД через SSH с синхронизацией."""
        try:
            from app.utils.ssh_tunnel import SQLiteRemoteSync
            
            self._sync = SQLiteRemoteSync(
                ssh_host=self.config['ssh_host'],
                ssh_port=self.config['ssh_port'],
                ssh_user=self.config['ssh_user'],
                ssh_password=self.config['ssh_password'] or None,
                ssh_key_path=self.config['ssh_key_path'] or None,
                ssh_key_password=self.config['ssh_key_password'] or None,
                remote_db_path=self.config['remote_db_path'],
                local_db_path=self._local_db_path
            )
            
            logger.info(f"Синхронизация удалённой БД: {self.config['remote_db_path']}")
            if not self._sync.download():
                return {
                    'success': False,
                    'error': 'Не удалось скачать удалённую БД. Проверьте SSH-подключение.',
                    'mode': 'fallback_local'
                }
            
            return {
                'success': True,
                'mode': 'remote',
                'db_path': self._local_db_path,
                'remote_path': self.config['remote_db_path'],
                'message': f'Синхронизирована удалённая БД: {self.config["remote_db_path"]}'
            }
            
        except ImportError:
            return {
                'success': False,
                'error': 'Не установлены зависимости для SSH. Установите: pip install paramiko sshtunnel',
                'mode': 'error'
            }
        except Exception as e:
            return {
                'success': False,
                'error': f'Ошибка подключения к удалённой БД: {str(e)}',
                'mode': 'error'
            }
    
    def close(self):
        """Закрывает подключение и синхронизирует изменения."""
        if self._sync and self.config['auto_sync'] and self._modified:
            logger.info("Синхронизация изменений с удалённой БД...")
            self._sync.upload()
        
        if self._sync:
            self._sync._disconnect_ssh()
            self._sync = None
    
    def get_connection(self) -> sqlite3.Connection:
        """Возвращает sqlite3.Connection для прямого использования."""
        return sqlite3.connect(self._local_db_path)
    
    def mark_modified(self):
        """Отмечает, что данные были изменены (нужна синхронизация)."""
        self._modified = True
    
    def query(self, sql: str, params: tuple = None) -> pd.DataFrame:
        """Выполняет SELECT-запрос."""
        conn = sqlite3.connect(self._local_db_path)
        try:
            if params:
                df = pd.read_sql_query(sql, conn, params=params)
            else:
                df = pd.read_sql_query(sql, conn)
            return df
        finally:
            conn.close()
    
    def execute(self, sql: str, params: tuple = None):
        """Выполняет INSERT/UPDATE/DELETE-запрос."""
        conn = sqlite3.connect(self._local_db_path)
        try:
            cursor = conn.cursor()
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            conn.commit()
            self.mark_modified()
        finally:
            conn.close()
    
    def executemany(self, sql: str, rows: list):
        """Выполняет массовую вставку/обновление."""
        conn = sqlite3.connect(self._local_db_path)
        try:
            cursor = conn.cursor()
            cursor.executemany(sql, rows)
            conn.commit()
            self.mark_modified()
        finally:
            conn.close()


def get_db_connection(**kwargs) -> DatabaseConnection:
    """
    Фабрика подключений к БД.
    
    Пример:
        with get_db_connection() as conn:
            df = conn.query("SELECT * FROM components")
    """
    return DatabaseConnection(**kwargs)


# ============================================================
# СТАРЫЕ ФУНКЦИИ (обратная совместимость)
# Теперь используют DatabaseConnection
# ============================================================

def _get_db_path(db_path: str = None) -> str:
    """Возвращает путь к БД с учётом конфигурации."""
    if db_path:
        return db_path
    return _db_config.get('db_path', 'pellets_data.db')

def init_db(db_path):
    """Инициализация базы данных и создание таблиц с индексами."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('PRAGMA journal_mode = WAL;')
    cursor.execute('PRAGMA synchronous = NORMAL;')
    cursor.execute('PRAGMA cache_size = -64000;')
    cursor.execute('PRAGMA temp_store = MEMORY;')

    # Существующие таблицы
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS measured_parameters (
        composition TEXT PRIMARY KEY,
        density REAL,
        kf REAL,
        kt REAL,
        h REAL,
        mass_loss REAL,
        tign REAL,
        tb REAL,
        tau_d1 REAL,
        tau_d2 REAL,
        tau_b REAL,
        co2 REAL,
        co REAL,
        so2 REAL,
        nox REAL,
        q REAL,
        ad REAL,
        war REAL,
        vd REAL,
        cd REAL,
        hd REAL,
        nd REAL,
        sd REAL,
        od REAL
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS components (
        component TEXT PRIMARY KEY,
        war REAL,
        ad REAL,
        vd REAL,
        q REAL,
        cd REAL,
        hd REAL,
        nd REAL,
        sd REAL,
        od REAL,
        ro REAL,
        cost_raw REAL,
        cost_crush REAL,
        cost_granule REAL
    )
    ''')

    # НОВЫЕ ТАБЛИЦЫ ДЛЯ ML
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS ml_optimizations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        target_property TEXT NOT NULL,
        maximize BOOLEAN NOT NULL,
        optimal_composition_json TEXT NOT NULL,
        optimal_value REAL NOT NULL,
        constraints_json TEXT,
        algorithm TEXT,
        model_metrics_json TEXT,
        created_by TEXT DEFAULT 'ml_system'
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS ml_model_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        target_property TEXT NOT NULL,
        algorithm TEXT NOT NULL,
        r2_score REAL,
        mae REAL,
        cv_r2 REAL,
        feature_importance_json TEXT,
        training_data_size INTEGER,
        is_active BOOLEAN DEFAULT 1
    )
    ''')

    # Таблица системных настроек (G6, G2)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS system_settings (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_by TEXT
    )
    ''')

    # Таблица теневого логирования ML v2 расхождений (G2)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS ml_shadow_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        target_property TEXT,
        legacy_value REAL,
        v2_value REAL,
        delta REAL,
        in_domain INTEGER,
        informative INTEGER,
        details TEXT
    )
    ''')

    # Таблица сохранённых рецептов (серверная история для оператора и лаборатории)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS saved_recipes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        recipe_name TEXT,
        composition_json TEXT NOT NULL,
        predictions_json TEXT,
        lab_actuals_json TEXT,
        residuals_json TEXT,
        notes TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')

    # Добавление индексов
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_composition ON measured_parameters(composition)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_component ON components(component)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_ml_timestamp ON ml_optimizations(timestamp)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_ml_property ON ml_optimizations(target_property)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_ml_metrics_property ON ml_model_metrics(target_property)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_ml_metrics_active ON ml_model_metrics(is_active)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_shadow_property ON ml_shadow_logs(target_property)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_shadow_timestamp ON ml_shadow_logs(timestamp)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_saved_recipes_user ON saved_recipes(user_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_saved_recipes_created ON saved_recipes(created_at)')

    conn.commit()
    conn.close()
    
    # Запуск миграции для существующих баз
    try:
        check_and_migrate_db(db_path)
    except Exception as e:
        print(f"⚠️ Ошибка при миграции БД: {e}")

def check_and_migrate_db(db_path):
    """Проверяет и добавляет недостающие колонки в существующие таблицы."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('PRAGMA journal_mode = WAL;')
    cursor.execute('PRAGMA synchronous = NORMAL;')
    cursor.execute('PRAGMA cache_size = -64000;')
    cursor.execute('PRAGMA temp_store = MEMORY;')
    
    # 1. Проверка таблицы components
    cursor.execute("PRAGMA table_info(components)")
    columns = [row[1] for row in cursor.fetchall()]
    
    new_columns = {
        'ro': 'REAL',
        'cost_raw': 'REAL',
        'cost_crush': 'REAL',
        'cost_granule': 'REAL'
    }
    
    for col, dtype in new_columns.items():
        if col not in columns:
            print(f"🔧 Миграция: Добавление колонки {col} в таблицу components")
            cursor.execute(f"ALTER TABLE components ADD COLUMN {col} {dtype}")

    # 2. Проверка таблицы measured_parameters
    cursor.execute("PRAGMA table_info(measured_parameters)")
    measured_columns = [row[1] for row in cursor.fetchall()]

    measured_new_columns = {
        'war': 'REAL',
        'vd': 'REAL',
        'cd': 'REAL',
        'hd': 'REAL',
        'nd': 'REAL',
        'sd': 'REAL',
        'od': 'REAL',
        'source': "TEXT DEFAULT 'laboratory'",
        'is_questionable': 'INTEGER DEFAULT 0'
    }

    for col, dtype in measured_new_columns.items():
        if col not in measured_columns:
            print(f"🔧 Миграция: Добавление колонки {col} в таблицу measured_parameters")
            cursor.execute(f"ALTER TABLE measured_parameters ADD COLUMN {col} {dtype}")

    # 3. Проверка таблиц system_settings и ml_shadow_logs
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS system_settings (
        key TEXT PRIMARY KEY,
        value TEXT,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_by TEXT
    )
    ''')
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS ml_shadow_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
        target_property TEXT,
        legacy_value REAL,
        v2_value REAL,
        delta REAL,
        in_domain INTEGER,
        informative INTEGER,
        details TEXT
    )
    ''')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_shadow_property ON ml_shadow_logs(target_property)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_shadow_timestamp ON ml_shadow_logs(timestamp)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_measured_source ON measured_parameters(source)')
    try:
        from app.services.recipe_schema import migrate_saved_recipes
        migrated = migrate_saved_recipes(conn)
        if migrated:
            print(f"🔧 Миграция: обновлено рецептов до схемы 1: {migrated}")
    except Exception as exc:
        print(f"⚠️ Миграция рецептов пропущена: {exc}")
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_measured_questionable ON measured_parameters(is_questionable)')
            
    conn.commit()
    conn.close()

def insert_data(db_path, table, data):
    """Пакетная вставка данных."""
    max_rows_per_request = int(os.environ.get('DB_MAX_INSERT_ROWS_PER_REQUEST', '50000'))
    batch_size = int(os.environ.get('DB_INSERT_BATCH_SIZE', '1000'))
    if batch_size < 1:
        batch_size = 1000

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    if len(data) > max_rows_per_request:
        raise ValueError(
            f"Слишком большой объём вставки: {len(data)} строк. "
            f"Лимит на запрос: {max_rows_per_request}"
        )

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('PRAGMA journal_mode = WAL;')
    cursor.execute('PRAGMA synchronous = NORMAL;')
    cursor.execute('PRAGMA cache_size = -64000;')
    cursor.execute('PRAGMA temp_store = MEMORY;')
    try:
        if table == "measured_parameters":
            expected_columns = ['composition', 'density', 'kf', 'kt', 'h', 'mass_loss',
                              'tign', 'tb', 'tau_d1', 'tau_d2', 'tau_b',
                              'co2', 'co', 'so2', 'nox', 'q', 'ad',
                              'war', 'vd', 'cd', 'hd', 'nd', 'sd', 'od']
            numeric_columns = [col for col in expected_columns if col != 'composition']

            # Добавляем недостающие колонки как None
            for col in expected_columns:
                if col not in data.columns:
                    data[col] = None

            data = data[expected_columns].copy()
            for col in numeric_columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')

            cols_str = ', '.join(expected_columns)
            placeholders_str = ', '.join(['?'] * len(expected_columns))
            query = f'''
            INSERT OR REPLACE INTO measured_parameters ({cols_str}) VALUES ({placeholders_str})
            '''
            records = [tuple(row) for _, row in data.iterrows()]
            for idx in range(0, len(records), batch_size):
                cursor.executemany(query, records[idx:idx + batch_size])

        elif table == "components":
            expected_columns = ['component', 'war', 'ad', 'vd', 'q', 'cd', 'hd', 'nd', 'sd', 'od',
                               'ro', 'cost_raw', 'cost_crush', 'cost_granule']
            numeric_columns = [col for col in expected_columns if col != 'component']

            # Приводим к фиксированному контракту колонок, чтобы размер records
            # всегда соответствовал INSERT выражению.
            for col in expected_columns:
                if col not in data.columns:
                    data[col] = None

            data = data[expected_columns].copy()
            for col in numeric_columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')

            comp_cols_str = ', '.join(expected_columns)
            comp_placeholders_str = ', '.join(['?'] * len(expected_columns))
            query = f'''
            INSERT OR REPLACE INTO components ({comp_cols_str}) VALUES ({comp_placeholders_str})
            '''
            records = [tuple(row) for _, row in data.iterrows()]
            for idx in range(0, len(records), batch_size):
                cursor.executemany(query, records[idx:idx + batch_size])
        else:
            raise ValueError(f"Недопустимая таблица для вставки: {table}")

        conn.commit()
    finally:
        conn.close()

def insert_ml_optimization(db_path, optimization_data):
    """Сохраняет результат ML оптимизации в базу"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('PRAGMA journal_mode = WAL;')
    cursor.execute('PRAGMA synchronous = NORMAL;')
    cursor.execute('PRAGMA cache_size = -64000;')
    cursor.execute('PRAGMA temp_store = MEMORY;')
    
    query = '''
    INSERT INTO ml_optimizations 
    (target_property, maximize, optimal_composition_json, optimal_value, constraints_json, algorithm, model_metrics_json)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    '''
    
    cursor.execute(query, (
        optimization_data['target_property'],
        optimization_data['maximize'],
        json.dumps(optimization_data['optimal_composition']),
        optimization_data['optimal_value'],
        json.dumps(optimization_data.get('constraints', {})),
        optimization_data.get('algorithm', 'gradient_boosting'),
        json.dumps(optimization_data.get('model_metrics', {}))
    ))
    
    conn.commit()
    conn.close()

def insert_ml_model_metrics(db_path, metrics_data):
    """Сохраняет метрики ML модели в базу"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('PRAGMA journal_mode = WAL;')
    cursor.execute('PRAGMA synchronous = NORMAL;')
    cursor.execute('PRAGMA cache_size = -64000;')
    cursor.execute('PRAGMA temp_store = MEMORY;')
    
    # Деактивируем старые метрики для этого свойства
    cursor.execute(
        'UPDATE ml_model_metrics SET is_active = 0 WHERE target_property = ? AND algorithm = ?',
        (metrics_data['target_property'], metrics_data['algorithm'])
    )
    
    query = '''
    INSERT INTO ml_model_metrics 
    (target_property, algorithm, r2_score, mae, cv_r2, feature_importance_json, training_data_size)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    '''
    
    cursor.execute(query, (
        metrics_data['target_property'],
        metrics_data['algorithm'],
        metrics_data.get('r2_score'),
        metrics_data.get('mae'),
        metrics_data.get('cv_r2'),
        json.dumps(metrics_data.get('feature_importance', {})),
        metrics_data.get('training_data_size', 0)
    ))
    
    conn.commit()
    conn.close()

def get_ml_optimizations(db_path, limit=50):
    """Получает историю ML оптимизаций"""
    conn = sqlite3.connect(db_path)
    query = '''
    SELECT id, timestamp, target_property, maximize, optimal_composition_json, optimal_value, constraints_json, algorithm, model_metrics_json, created_by
    FROM ml_optimizations 
    ORDER BY timestamp DESC 
    LIMIT ?
    '''
    df = pd.read_sql_query(query, conn, params=(limit,))
    conn.close()
    
    # Парсим JSON поля
    if not df.empty:
        df['optimal_composition'] = df['optimal_composition_json'].apply(json.loads)
        df['constraints'] = df['constraints_json'].apply(lambda x: json.loads(x) if x else {})
        df['model_metrics'] = df['model_metrics_json'].apply(lambda x: json.loads(x) if x else {})
    
    return df

def get_active_ml_models(db_path):
    """Получает активные ML модели"""
    conn = sqlite3.connect(db_path)
    query = '''
    SELECT id, timestamp, target_property, algorithm, r2_score, mae, cv_r2, feature_importance_json, training_data_size, is_active
    FROM ml_model_metrics 
    WHERE is_active = 1 
    ORDER BY timestamp DESC
    '''
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    # Парсим JSON поля
    if not df.empty:
        df['feature_importance'] = df['feature_importance_json'].apply(json.loads)
    
    return df

def add_ml_optimization_to_training_data(db_path, optimization_data, actual_properties=None):
    """Добавляет успешную ML оптимизацию в тренировочные данные"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute('PRAGMA journal_mode = WAL;')
    cursor.execute('PRAGMA synchronous = NORMAL;')
    cursor.execute('PRAGMA cache_size = -64000;')
    cursor.execute('PRAGMA temp_store = MEMORY;')
    
    # Создаем текстовое представление состава
    composition_text = ", ".join([f"{v}% {k}" for k, v in optimization_data['optimal_composition'].items()])
    
    # Если есть реальные измерения, используем их, иначе оставляем NULL
    if actual_properties:
        query = '''
        INSERT OR REPLACE INTO measured_parameters 
        (composition, density, kf, kt, h, mass_loss, tign, tb, tau_d1, tau_d2, tau_b, co2, co, so2, nox, q, ad, war, vd, cd, hd, nd, sd, od)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        '''
        cursor.execute(query, (
            composition_text,
            actual_properties.get('density'),
            actual_properties.get('kf'),
            actual_properties.get('kt'),
            actual_properties.get('h'),
            actual_properties.get('mass_loss'),
            actual_properties.get('tign'),
            actual_properties.get('tb'),
            actual_properties.get('tau_d1'),
            actual_properties.get('tau_d2'),
            actual_properties.get('tau_b'),
            actual_properties.get('co2'),
            actual_properties.get('co'),
            actual_properties.get('so2'),
            actual_properties.get('nox'),
            actual_properties.get('q'),
            actual_properties.get('ad'),
            actual_properties.get('war'),
            actual_properties.get('vd'),
            actual_properties.get('cd'),
            actual_properties.get('hd'),
            actual_properties.get('nd'),
            actual_properties.get('sd'),
            actual_properties.get('od')
        ))
    else:
        # Добавляем только состав, свойства будут NULL (для предсказания)
        query = '''
        INSERT OR IGNORE INTO measured_parameters (composition) VALUES (?)
        '''
        cursor.execute(query, (composition_text,))
    
    conn.commit()
    conn.close()


def update_ml_optimization_with_actual(db_path, optimization_id, actual_properties):
    """Обновляет запись ML оптимизации реальными измерениями и добавляет данные в тренировочный набор."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Получаем оптимизацию
        cursor.execute('SELECT optimal_composition_json FROM ml_optimizations WHERE id = ?', (optimization_id,))
        row = cursor.fetchone()
        if not row:
            conn.close()
            return False
        
        # Получаем оптимальный состав из JSON
        optimal_composition = json.loads(row[0])  # optimal_composition_json
        composition_text = ", ".join([f"{v}% {k}" for k, v in optimal_composition.items()])
        
        # Добавляем реальные измерения в measured_parameters
        query = '''
        INSERT OR REPLACE INTO measured_parameters 
        (composition, density, kf, kt, h, mass_loss, tign, tb, tau_d1, tau_d2, tau_b, co2, co, so2, nox, q, ad, war, vd, cd, hd, nd, sd, od)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        '''
        cursor.execute(query, (
            composition_text,
            actual_properties.get('density'),
            actual_properties.get('kf'),
            actual_properties.get('kt'),
            actual_properties.get('h'),
            actual_properties.get('mass_loss'),
            actual_properties.get('tign'),
            actual_properties.get('tb'),
            actual_properties.get('tau_d1'),
            actual_properties.get('tau_d2'),
            actual_properties.get('tau_b'),
            actual_properties.get('co2'),
            actual_properties.get('co'),
            actual_properties.get('so2'),
            actual_properties.get('nox'),
            actual_properties.get('q'),
            actual_properties.get('ad'),
            actual_properties.get('war'),
            actual_properties.get('vd'),
            actual_properties.get('cd'),
            actual_properties.get('hd'),
            actual_properties.get('nd'),
            actual_properties.get('sd'),
            actual_properties.get('od')
        ))
        
        conn.commit()
        conn.close()
        return True
        
    except Exception as e:
        print(f"Ошибка обновления оптимизации: {e}")
        return False


ALLOWED_TABLES = {'measured_parameters', 'components', 'ml_optimizations', 'ml_model_metrics', 'system_settings', 'ml_shadow_logs', 'saved_recipes'}

_components_cache = {}
_components_cache_time = 0.0

def query_db(db_path, table, query="SELECT * FROM {}", params=None):
    """Запрос данных из таблицы с кэшированием справочника components."""
    global _components_cache, _components_cache_time
    if table not in ALLOWED_TABLES:
        raise ValueError(f"Недопустимое имя таблицы: {table}")

    # Кэш справочника компонентов на 60 секунд
    if table == 'components' and params is None and query == "SELECT * FROM {}":
        now = time.time()
        if db_path in _components_cache and (now - _components_cache_time < 60.0):
            return _components_cache[db_path].copy()

    conn = sqlite3.connect(db_path)
    if params:
        df = pd.read_sql_query(query.format(table), conn, params=params)
    else:
        df = pd.read_sql_query(query.format(table), conn)
    conn.close()

    if table == 'components' and params is None and query == "SELECT * FROM {}":
        _components_cache[db_path] = df.copy()
        _components_cache_time = time.time()

    return df


# ============================================================
# ХЕЛПЕРЫ ДЛЯ АДМИН-ПАНЕЛИ (ФАЗА G: G2, G4, G6)
# ============================================================

def get_system_settings(db_path: str) -> Dict[str, Any]:
    """Возвращает системные настройки в виде словаря."""
    settings = {}
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT key, value, updated_at, updated_by FROM system_settings")
        for row in cur.fetchall():
            settings[row['key']] = row['value']
        conn.close()
    except Exception as e:
        logger.warning(f"Не удалось прочитать system_settings: {e}")
    return settings


def get_system_setting(db_path: str, key: str, default: Any = None) -> Any:
    """Возвращает значение конкретной системной настройки."""
    settings = get_system_settings(db_path)
    return settings.get(key, default)


def set_system_setting(db_path: str, key: str, value: str, updated_by: Optional[str] = None) -> bool:
    """Устанавливает значение системной настройки."""
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute('''
            INSERT INTO system_settings (key, value, updated_at, updated_by)
            VALUES (?, ?, CURRENT_TIMESTAMP, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = CURRENT_TIMESTAMP,
                updated_by = excluded.updated_by
        ''', (str(key), str(value), updated_by))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Ошибка сохранения настройки {key}: {e}")
        return False


def get_shadow_logs(db_path: str, limit: int = 100, property_name: Optional[str] = None) -> list:
    """Возвращает последние записи теневого логирования ML v2 (G2)."""
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        if property_name and property_name.strip():
            cur.execute('''
                SELECT id, timestamp, target_property, legacy_value, v2_value, delta, in_domain, informative, details
                FROM ml_shadow_logs
                WHERE target_property = ?
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (property_name.strip(), max(1, min(limit, 500))))
        else:
            cur.execute('''
                SELECT id, timestamp, target_property, legacy_value, v2_value, delta, in_domain, informative, details
                FROM ml_shadow_logs
                ORDER BY timestamp DESC
                LIMIT ?
            ''', (max(1, min(limit, 500)),))
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows
    except Exception as e:
        logger.warning(f"Не удалось получить теневой лог: {e}")
        return []


def clear_shadow_logs(db_path: str) -> int:
    """Очищает теневой лог ML v2."""
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("DELETE FROM ml_shadow_logs")
        deleted = cur.rowcount
        conn.commit()
        conn.close()
        return deleted
    except Exception as e:
        logger.error(f"Ошибка очистки ml_shadow_logs: {e}")
        return 0


def get_recipes_paged(
    db_path: str,
    page: int = 1,
    per_page: int = 25,
    source_filter: Optional[str] = None,
    questionable_filter: Optional[int] = None,
    search: Optional[str] = None,
) -> tuple[list, int]:
    """Возвращает страницу рецептов с фильтрацией по источнику и сомнительности (G4)."""
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()

        where_clauses = []
        params = []

        if source_filter and source_filter.strip() and source_filter != 'all':
            where_clauses.append("COALESCE(source, 'laboratory') = ?")
            params.append(source_filter.strip())

        if questionable_filter is not None:
            where_clauses.append("COALESCE(is_questionable, 0) = ?")
            params.append(1 if questionable_filter else 0)

        if search and search.strip():
            where_clauses.append("composition LIKE ?")
            params.append(f"%{search.strip()}%")

        where_str = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        # Счётчик
        cur.execute(f"SELECT COUNT(*) AS cnt FROM measured_parameters {where_str}", tuple(params))  # nosec: B608
        total = int(cur.fetchone()['cnt'])

        # Пагинация
        offset = max(0, (page - 1) * per_page)
        query_sql = (
            "SELECT composition, density, kf, kt, mass_loss, tign, tb, co, co2, "  # nosec: B608
            "COALESCE(source, 'laboratory') AS source, "
            "COALESCE(is_questionable, 0) AS is_questionable "
            "FROM measured_parameters "
            + where_str
            + " ORDER BY composition ASC LIMIT ? OFFSET ?"
        )
        cur.execute(query_sql, tuple(params + [per_page, offset]))  # nosec: B608
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows, total
    except Exception as e:
        logger.warning(f"Ошибка выборки рецептов: {e}")
        return [], 0


def toggle_recipe_questionable(db_path: str, composition: str) -> Optional[int]:
    """Переключает статус сомнительности рецепта (0 <-> 1) (G4)."""
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT is_questionable FROM measured_parameters WHERE composition = ?", (composition,))
        row = cur.fetchone()
        if not row:
            conn.close()
            return None
        current = 1 if row[0] else 0
        new_val = 0 if current else 1
        cur.execute("UPDATE measured_parameters SET is_questionable = ? WHERE composition = ?", (new_val, composition))
        conn.commit()
        conn.close()
        return new_val
    except Exception as e:
        logger.error(f"Ошибка переключения статуса сомнительности: {e}")
        return None


def update_recipe_source(db_path: str, composition: str, new_source: str) -> bool:
    """Обновляет источник рецепта (laboratory, literature, ml_prediction) (G4)."""
    if new_source not in ('laboratory', 'literature', 'ml_prediction'):
        return False
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("UPDATE measured_parameters SET source = ? WHERE composition = ?", (new_source, composition))
        success = cur.rowcount > 0
        conn.commit()
        conn.close()
        return success
    except Exception as e:
        logger.error(f"Ошибка смены источника рецепта: {e}")
        return False
