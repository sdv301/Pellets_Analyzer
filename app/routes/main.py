# app/routes/main.py — Основные роуты (dashboard, upload, search, tables)
import os
import json
import re
import pandas as pd
from flask import Blueprint, render_template, request, jsonify, session, flash, redirect, url_for
from app.auth.auth import login_required
from app.database.database import query_db
from app.services.data_processor import process_data_source
from app.services.gui import generate_graph, get_data_statistics

main_bp = Blueprint('main', __name__)

# Путь к БД — будет установлен при инициализации
_db_path = 'pellets_data.db'
_SESSION_PREVIEW_MAX_ROWS = 5000
_SESSION_PREVIEW_MAX_COLS = 25
_HTML_PREVIEW_MAX_COLS = 20


def set_db_path(path):
    global _db_path
    _db_path = path


def get_uploaded_files():
    """Возвращает список загруженных файлов"""
    upload_folder = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'Uploads')
    return os.listdir(upload_folder) if os.path.exists(upload_folder) else []


def _compact_dataframe(df: pd.DataFrame, max_rows=500, max_cols=20) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    compact = df.iloc[:max_rows].copy()
    if len(compact.columns) > max_cols:
        priority_cols = [
            'composition', 'component', 'q', 'ad', 'war', 'density',
            'kf', 'kt', 'cost_raw', 'cost_crush', 'cost_granule'
        ]
        selected = [col for col in priority_cols if col in compact.columns]
        for col in compact.columns:
            if len(selected) >= max_cols:
                break
            if col not in selected:
                selected.append(col)
        compact = compact[selected]
    return compact


def _to_preview_html(df: pd.DataFrame, max_rows=20, max_cols=_HTML_PREVIEW_MAX_COLS) -> str:
    if df is None or df.empty:
        return ''
    compact = _compact_dataframe(df, max_rows=max_rows, max_cols=max_cols)
    compact = compact.where(pd.notna(compact), '')
    return compact.to_html(classes='table table-striped table-sm', index=False, na_rep='')


_COMPONENT_SHARE_RE = re.compile(r'(\d+(?:\.\d+)?)%\s*([^%,+]+?)(?=\s*[,+%]|$)')


def component_mention_counts(compositions) -> list:
    """Считает упоминания сырья по долям «N% имя», а не по первому слову строки."""
    from collections import Counter
    counts = Counter()
    labels = {}
    for text in compositions:
        matches = _COMPONENT_SHARE_RE.findall(str(text))
        for _share, name in matches:
            cleaned = re.sub(r'\s+', ' ', name.strip(" .:;\"'").replace('_', ' ')).strip()
            if not cleaned:
                continue
            key = cleaned.casefold()
            labels.setdefault(key, cleaned[:1].upper() + cleaned[1:])
            counts[key] += 1
    ranked = counts.most_common(7)
    return [(labels[key], count) for key, count in ranked]


def _store_session_preview(key: str, df: pd.DataFrame):
    compact = _compact_dataframe(df, max_rows=_SESSION_PREVIEW_MAX_ROWS, max_cols=_SESSION_PREVIEW_MAX_COLS)
    session[key] = compact.to_json(orient='records', force_ascii=False)


def _query_table_count(table_name: str) -> int:
    count_df = query_db(_db_path, table_name, query="SELECT COUNT(*) AS cnt FROM {}")
    if count_df.empty:
        return 0
    return int(count_df.iloc[0]['cnt'])


def _query_table_page(table_name: str, page: int, per_page: int) -> pd.DataFrame:
    offset = max(0, (page - 1) * per_page)
    return query_db(_db_path, table_name, query="SELECT * FROM {} LIMIT ? OFFSET ?", params=(per_page, offset))


@main_bp.route('/')
@main_bp.route('/landing')
def index():
    """Лендинг-визитка — доступна без авторизации."""
    from flask import current_app
    if current_app.config.get('UI_V2', False) or request.args.get('v2') == '1':
        return render_template('landing_v2.html')
    return render_template('landing.html')


@main_bp.route('/dashboard')
@login_required
def dashboard():
    uploaded_files = get_uploaded_files()
    show_data = session.get('show_data', False)

    total_measured_count = 0
    total_components_count = 0
    total_recipes_count = 0
    recent_optimizations = []
    chart_labels = []
    chart_data = []

    from app.services.ml_v2.switch import model_version, shadow_enabled
    active_model_ver = model_version()
    is_shadow = shadow_enabled()

    try:
        total_measured_count = _query_table_count("measured_parameters")
        total_components_count = _query_table_count("components")

        # Число уникальных рецептур в базе (F1)
        recipes_df = query_db(
            _db_path,
            "measured_parameters",
            query="SELECT COUNT(DISTINCT composition) AS cnt FROM {} WHERE composition IS NOT NULL",
        )
        if not recipes_df.empty and 'cnt' in recipes_df.columns:
            total_recipes_count = int(recipes_df.iloc[0]['cnt'])
        else:
            total_recipes_count = total_measured_count

        # Последние ML-оптимизации и расчёты (F1)
        try:
            from app.database.database import get_ml_optimizations
            opts_df = get_ml_optimizations(_db_path, limit=5)
            if not opts_df.empty:
                recent_optimizations = opts_df.to_dict('records')
        except Exception:
            recent_optimizations = []

        # Для ускорения дашборда используем выборку, а не полный набор.
        # Этого достаточно для сводной визуализации в виджете.
        measured_preview = query_db(
            _db_path,
            "measured_parameters",
            query="SELECT composition FROM {} WHERE composition IS NOT NULL LIMIT ?",
            params=(2000,),
        )
        if not measured_preview.empty and 'composition' in measured_preview.columns:
            raw_compositions = measured_preview['composition'].astype(str).tolist()
            top_comps = component_mention_counts(raw_compositions)
            chart_labels = [item[0] for item in top_comps]
            chart_data = [item[1] for item in top_comps]

        if total_measured_count > 0 or total_components_count > 0:
            show_data = True
            session['show_data'] = True
    except Exception as e:
        print(f"Ошибка при получении статистики для дашборда: {e}")

    return render_template(
        'index.html',
        segment='Главная',
        uploaded_files=uploaded_files,
        show_data=show_data,
        total_measured_count=total_measured_count,
        total_components_count=total_components_count,
        total_recipes_count=total_recipes_count,
        model_version=active_model_ver,
        shadow_active=is_shadow,
        recent_optimizations=recent_optimizations,
        chart_labels=chart_labels,
        chart_data=chart_data
    )


@main_bp.route('/', methods=['POST'])
@login_required
def upload_file():
    uploaded_files = get_uploaded_files()
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'Файл не предоставлен.', 'uploaded_files': uploaded_files})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'Файл не выбран.', 'uploaded_files': uploaded_files})

    from werkzeug.utils import secure_filename
    from flask import current_app
    from app.utils.security import is_safe_path

    upload_folder = current_app.config.get('UPLOAD_FOLDER') or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'Uploads')
    clean_filename = secure_filename(file.filename)
    if not clean_filename:
        flash('Недопустимое имя файла.', 'danger')
        return jsonify({'success': False, 'message': 'Недопустимое имя файла.', 'uploaded_files': uploaded_files}), 400

    ext = os.path.splitext(clean_filename)[1].lower()
    if ext not in ('.csv', '.xlsx', '.xls'):
        flash('Недопустимый формат файла.', 'danger')
        return jsonify({'success': False, 'message': 'Недопустимый формат файла.', 'uploaded_files': uploaded_files}), 400

    file_path = os.path.join(upload_folder, clean_filename)
    if not is_safe_path(upload_folder, file_path):
        flash('Недопустимый путь к файлу.', 'danger')
        return jsonify({'success': False, 'message': 'Недопустимый путь к файлу.', 'uploaded_files': uploaded_files}), 400

    os.makedirs(upload_folder, exist_ok=True)
    if file:
        file.save(file_path)
        try:
            messages, components_sheet_name, sheet_data = process_data_source(file_path, _db_path)

            measured_data = query_db(_db_path, "measured_parameters")
            components_data = query_db(_db_path, "components")

            if not sheet_data:
                flash('Файл не содержит данных для отображения.', 'warning')
            else:
                flash(f'Загружено {len(sheet_data)} листов из файла {file.filename}.', 'success')

            session['sheet_data'] = [
                {'name': s['name'], 'data': s['data'].to_json(orient='records', force_ascii=False)} for s in sheet_data
            ]
            session['components_sheet_name'] = components_sheet_name
            session['show_data'] = True
            _store_session_preview('measured_data', measured_data)
            _store_session_preview('components_data', components_data)

            flash(f'Данные сохранены в сессию: {len(sheet_data)} листов.', 'info')

            return jsonify({
                'success': True,
                'message': 'Файл успешно загружен.',
                'uploaded_files': uploaded_files,
                'messages': messages,
                'measured_data': _to_preview_html(measured_data, max_rows=20),
                'components_data': _to_preview_html(components_data, max_rows=20),
                'total_measured': len(measured_data),
                'total_components': len(components_data),
                'refresh_page': True
            })
        except Exception as e:
            flash(f'Ошибка обработки файла {file.filename}: {str(e)}', 'danger')
            return jsonify({'success': False, 'message': f'Ошибка обработки файла: {str(e)}', 'uploaded_files': uploaded_files})

    flash('Недопустимый формат файла.', 'danger')
    return jsonify({'success': False, 'message': 'Недопустимый формат файла.', 'uploaded_files': uploaded_files})


@main_bp.route('/load_file', methods=['POST'])
@login_required
def load_file():
    selected_file = request.form.get('selected_file')
    uploaded_files = get_uploaded_files()
    if not selected_file:
        return jsonify({'success': False, 'message': 'Файл не выбран.', 'uploaded_files': uploaded_files})

    from werkzeug.utils import secure_filename
    from flask import current_app
    from app.utils.security import is_safe_path

    clean_file = secure_filename(selected_file)
    if not clean_file or clean_file != selected_file:
        return jsonify({'success': False, 'message': f'Недопустимое имя файла: {selected_file}', 'uploaded_files': uploaded_files}), 400

    upload_folder = current_app.config.get('UPLOAD_FOLDER') or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'Uploads')
    file_path = os.path.join(upload_folder, clean_file)
    if not is_safe_path(upload_folder, file_path) or not os.path.exists(file_path):
        return jsonify({'success': False, 'message': f'Файл {clean_file} не найден.', 'uploaded_files': uploaded_files}), 404

    try:
        process_messages, components_sheet_name, sheet_data = process_data_source(file_path, _db_path)
        for msg in process_messages:
            category = "danger" if "Error" in msg or "Warning" in msg else "success"
            flash(msg, category)

        measured_data = query_db(_db_path, "measured_parameters")
        components_data = query_db(_db_path, "components")
        graph, message, compositions = generate_graph(measured_data)

        if measured_data.empty and components_data.empty:
            return jsonify({'success': False, 'message': 'Данные обработаны, но таблицы пусты. Проверьте формат файла или названия столбцов.', 'uploaded_files': uploaded_files})

        session['show_data'] = True
        session['data_loaded'] = True
        _store_session_preview('measured_data', measured_data)
        _store_session_preview('components_data', components_data)
        session['graph'] = graph
        session['components_sheet_name'] = components_sheet_name

        return jsonify({
            'success': True,
            'message': f'Данные из файла {selected_file} успешно загружены.',
            'measured_data': _to_preview_html(measured_data, max_rows=10),
            'components_data': _to_preview_html(components_data, max_rows=10),
            'graph': graph,
            'uploaded_files': uploaded_files,
            'components_sheet_name': components_sheet_name,
            'total_measured': len(measured_data),
            'total_components': len(components_data)
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'Ошибка обработки файла {selected_file}: {str(e)}', 'uploaded_files': uploaded_files})


@main_bp.route('/search', methods=['POST'])
@login_required
def search():
    try:
        search_columns = request.form.getlist('search_column')
        search_operators = request.form.getlist('search_operator')
        search_values = request.form.getlist('search_value')
        search_values_max = request.form.getlist('search_value_max')

        all_measured_data = query_db(_db_path, "measured_parameters")
        if all_measured_data.empty:
            return jsonify({'success': False, 'message': 'База данных пуста.'})

        filtered_data = all_measured_data.copy()
        applied_filters = 0

        for i in range(len(search_columns)):
            col = search_columns[i]
            if not col or col not in all_measured_data.columns:
                continue

            op = search_operators[i] if i < len(search_operators) else '='
            val = search_values[i].strip() if i < len(search_values) else ''
            val_max = search_values_max[i].strip() if i < len(search_values_max) else ''

            if not val and op != 'BETWEEN':
                continue

            applied_filters += 1

            try:
                if col == 'composition':
                    if op == 'LIKE' or op == '=':
                        mask = filtered_data[col].astype(str).str.contains(val, case=False, na=False)
                    elif op == '!=':
                        mask = ~filtered_data[col].astype(str).str.contains(val, case=False, na=False)
                    else:
                        mask = pd.Series([False] * len(filtered_data))
                    filtered_data = filtered_data[mask]
                    continue

                try:
                    f_val = float(val) if val else None
                    f_val_max = float(val_max) if val_max else None
                except (ValueError, TypeError):
                    continue

                if op == 'BETWEEN':
                    if f_val is not None and f_val_max is not None:
                        if f_val > f_val_max:
                            continue
                        mask = (filtered_data[col] >= f_val) & (filtered_data[col] <= f_val_max)
                    else:
                        continue
                elif op == 'APPROX':
                    if f_val is not None:
                        tolerance = f_val * 0.05
                        mask = (filtered_data[col] >= f_val - tolerance) & (filtered_data[col] <= f_val + tolerance)
                    else:
                        mask = pd.Series([False] * len(filtered_data))
                elif op == 'CONTAINS':
                    if f_val is not None:
                        mask = filtered_data[col].astype(str).str.contains(str(f_val), na=False, regex=False)
                    else:
                        mask = pd.Series([False] * len(filtered_data))
                else:
                    if f_val is None:
                        continue
                    if op == '=':
                        mask = filtered_data[col].round(2) == round(f_val, 2)
                    elif op == '!=':
                        mask = filtered_data[col].round(2) != round(f_val, 2)
                    elif op == '>':
                        mask = filtered_data[col] > f_val
                    elif op == '>=':
                        mask = filtered_data[col] >= f_val
                    elif op == '<':
                        mask = filtered_data[col] < f_val
                    elif op == '<=':
                        mask = filtered_data[col] <= f_val
                    elif op == 'LIKE':
                        mask = filtered_data[col].astype(str).str.contains(str(val), na=False)
                    else:
                        mask = pd.Series([False] * len(filtered_data))

                filtered_data = filtered_data[mask]
            except Exception as e:
                print(f"Search criterion error for col {col}: {e}")
                continue

        if applied_filters == 0:
            return jsonify({'success': False, 'message': 'Критерии поиска не заданы.'})

        if filtered_data.empty:
            return jsonify({'success': True, 'message': 'Ничего не найдено', 'count': 0, 'refresh_page': True})

        filtered_for_session = _compact_dataframe(
            filtered_data,
            max_rows=_SESSION_PREVIEW_MAX_ROWS,
            max_cols=_SESSION_PREVIEW_MAX_COLS
        )
        is_truncated = len(filtered_for_session) < len(filtered_data)
        session['search_results'] = filtered_for_session.to_json(orient='records', force_ascii=False)
        session['search_performed'] = True
        message = f'Найдено записей: {len(filtered_for_session)}'
        if is_truncated:
            message += f' (показаны первые {_SESSION_PREVIEW_MAX_ROWS})'
        return jsonify({
            'success': True,
            'message': message,
            'count': len(filtered_for_session),
            'total_found': len(filtered_data),
            'refresh_page': True
        })
    except Exception as e:
        import traceback
        print(f"Search API Error: {traceback.format_exc()}")
        return jsonify({'success': False, 'message': f'Ошибка поиска: {str(e)}'})


@main_bp.route('/global_search', methods=['GET'])
@login_required
def global_search():
    query = request.args.get('q', '').strip()
    if not query or len(query) < 2:
        return jsonify({'success': False, 'results': []})

    try:
        like_query = f"%{query}%"
        results_df = query_db(
            _db_path,
            "measured_parameters",
            query="SELECT composition, q, ad FROM {} WHERE composition LIKE ? LIMIT ?",
            params=(like_query, 5),
        )
        if results_df.empty:
            return jsonify({'success': True, 'results': []})

        results = []
        for _, row in results_df.iterrows():
            results.append({
                'composition': row['composition'],
                'q': round(row['q'], 2) if pd.notna(row.get('q')) else None,
                'ad': round(row['ad'], 2) if pd.notna(row.get('ad')) else None
            })

        return jsonify({'success': True, 'results': results})
    except Exception as e:
        print(f"Global search error: {e}")
        return jsonify({'success': False, 'message': str(e)})


@main_bp.route('/api/notifications', methods=['GET'])
@login_required
def get_notifications():
    """Возвращает список системных и статусных уведомлений для колокольчика."""
    notifications = []

    # 1. Текущая модель
    try:
        from app.services.ml_v2.switch import model_version
        active_version = model_version()
        notifications.append({
            'id': 'model-status',
            'title': f'Модель ML: {active_version.upper()}',
            'message': 'Используется честная валидация v2' if active_version == 'v2' else 'Активна базовая модель legacy',
            'category': 'info',
            'time': 'Текущий статус'
        })
    except Exception:
        pass

    # 2. Количество образцов в базе
    try:
        df = query_db(_db_path, "measured_parameters", query="SELECT COUNT(*) as cnt FROM {}")
        cnt = int(df['cnt'].iloc[0]) if not df.empty else 0
        notifications.append({
            'id': 'db-samples',
            'title': 'База данных пеллет',
            'message': f'В системе зарегистрировано образцов: {cnt}',
            'category': 'success',
            'time': 'Актуально'
        })
    except Exception:
        pass

    # 3. Статус обучения
    try:
        from app.routes.ml import _read_training_status
        train_status = _read_training_status()
        if train_status and train_status.get('status') == 'training':
            notifications.append({
                'id': 'ml-training',
                'title': 'Обучение модели',
                'message': train_status.get('message', 'Идет обучение модели...'),
                'category': 'warning',
                'time': 'В процессе'
            })
    except Exception:
        pass

    return jsonify({'success': True, 'notifications': notifications})


@main_bp.route('/add_data', methods=['POST'])
@login_required
def add_data():
    try:
        data = {
            'composition': request.form.get('composition'),
            'density': float(request.form.get('density', '')) if request.form.get('density', '') else None,
            'kf': float(request.form.get('kf', '')) if request.form.get('kf', '') else None,
            'kt': float(request.form.get('kt', '')) if request.form.get('kt', '') else None,
            'h': float(request.form.get('h', '')) if request.form.get('h', '') else None,
            'mass_loss': float(request.form.get('mass_loss', '')) if request.form.get('mass_loss', '') else None,
            'tign': float(request.form.get('tign', '')) if request.form.get('tign', '') else None,
            'tb': float(request.form.get('tb', '')) if request.form.get('tb', '') else None,
            'tau_d1': float(request.form.get('tau_d1', '')) if request.form.get('tau_d1', '') else None,
            'tau_d2': float(request.form.get('tau_d2', '')) if request.form.get('tau_d2', '') else None,
            'tau_b': float(request.form.get('tau_b', '')) if request.form.get('tau_b', '') else None,
            'co2': float(request.form.get('co2', '')) if request.form.get('co2', '') else None,
            'co': float(request.form.get('co', '')) if request.form.get('co', '') else None,
            'so2': float(request.form.get('so2', '')) if request.form.get('so2', '') else None,
            'nox': float(request.form.get('nox', '')) if request.form.get('nox', '') else None,
            'q': float(request.form.get('q', '')) if request.form.get('q', '') else None,
            'ad': float(request.form.get('ad', '')) if request.form.get('ad', '') else None,
            'war': float(request.form.get('war', '')) if request.form.get('war', '') else None,
            'vd': float(request.form.get('vd', '')) if request.form.get('vd', '') else None,
            'cd': float(request.form.get('cd', '')) if request.form.get('cd', '') else None,
            'hd': float(request.form.get('hd', '')) if request.form.get('hd', '') else None,
            'nd': float(request.form.get('nd', '')) if request.form.get('nd', '') else None,
            'sd': float(request.form.get('sd', '')) if request.form.get('sd', '') else None,
            'od': float(request.form.get('od', '')) if request.form.get('od', '') else None
        }
        df = pd.DataFrame([data])
        from app.database.database import insert_data
        insert_data(_db_path, "measured_parameters", df)

        measured_data = query_db(_db_path, "measured_parameters")
        components_data = query_db(_db_path, "components")
        graph, message, compositions = generate_graph(measured_data)

        session['show_data'] = True
        session['data_loaded'] = True
        _store_session_preview('measured_data', measured_data)
        _store_session_preview('components_data', components_data)
        session['graph'] = graph

        return jsonify({
            'success': True,
            'message': 'Данные успешно добавлены.',
            'measured_data': _to_preview_html(measured_data, max_rows=10),
            'components_data': _to_preview_html(components_data, max_rows=10),
            'graph': graph,
            'uploaded_files': get_uploaded_files(),
            'components_sheet_name': session.get('components_sheet_name', 'Таблица компонентов'),
            'total_measured': len(measured_data),
            'total_components': len(components_data)
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'Ошибка при добавлении данных: {str(e)}', 'uploaded_files': get_uploaded_files()})


@main_bp.route('/tables')
@login_required
def tables():
    uploaded_files = get_uploaded_files()
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 10))

    search_performed = session.get('search_performed', False)
    quick_search = request.args.get('search', '').strip()

    if quick_search:
        try:
            measured_data = query_db(_db_path, "measured_parameters")
            if not measured_data.empty and 'composition' in measured_data.columns:
                mask = measured_data['composition'].astype(str) == quick_search
                filtered_data = measured_data[mask]
                session['search_results'] = filtered_data.to_json(orient='records', force_ascii=False)
                session['search_performed'] = True
                search_performed = True
        except Exception as e:
            print(f"Ошибка быстрого поиска: {e}")

    tables = []
    total_rows = []

    if search_performed:
        try:
            measured_data_json = session.get('search_results', '[]')
            measured_data = pd.read_json(measured_data_json) if measured_data_json != '[]' else pd.DataFrame()

            if not measured_data.empty:
                total_measured = len(measured_data)
                total_rows.append(total_measured)
                start_idx = (page - 1) * per_page
                end_idx = start_idx + per_page
                df_pag = measured_data.iloc[start_idx:end_idx] if total_measured > 0 else pd.DataFrame()

                tables.append({
                    'name': 'Результаты поиска',
                    'data': df_pag.to_html(classes='table table-striped table-sm', index=False) if not df_pag.empty else '<div class="alert alert-info">Ничего не найдено</div>'
                })
        except Exception as e:
            print(f"Ошибка загрузки результатов поиска: {e}")

    if not tables:
        total_measured = _query_table_count("measured_parameters")
        if total_measured > 0:
            total_rows.append(total_measured)
            df_pag = _query_table_page("measured_parameters", page, per_page)
            tables.append({
                'name': 'Измеренные параметры',
                'data': _to_preview_html(df_pag, max_rows=per_page, max_cols=_SESSION_PREVIEW_MAX_COLS) if not df_pag.empty else 'Таблица пуста.'
            })

        total_components = _query_table_count("components")
        if total_components > 0:
            total_rows.append(total_components)
            df_pag = _query_table_page("components", page, per_page)
            tables.append({
                'name': 'Компоненты',
                'data': _to_preview_html(df_pag, max_rows=per_page, max_cols=_SESSION_PREVIEW_MAX_COLS) if not df_pag.empty else 'Таблица пуста.'
            })

    show_data = len(tables) > 0

    return render_template(
        'Admin/tables.html',
        segment='Таблицы',
        uploaded_files=uploaded_files,
        tables=tables,
        show_data=show_data,
        page=page,
        per_page=per_page,
        total_rows=total_rows,
        search_performed=search_performed
    )


@main_bp.route('/clear_search', methods=['POST'])
@login_required
def clear_search():
    session.pop('search_results', None)
    session.pop('search_performed', None)
    return jsonify({'success': True, 'message': 'Поиск очищен, показаны все данные'})


@main_bp.route('/ai_analysis')
@login_required
def ai_analysis():
    uploaded_files = get_uploaded_files()
    return render_template('ai_analysis.html', segment='ИИ-анализ', uploaded_files=uploaded_files)


def _get_ai_ml_analyzer():
    from flask import current_app, has_app_context
    if has_app_context() and current_app.config.get('AI_ML_ANALYZER'):
        analyzer = current_app.config['AI_ML_ANALYZER']
        if getattr(analyzer, 'db_path', None) == _db_path:
            return analyzer
    from app.services.ai_ml_analyzer import AIMLAnalyzer
    analyzer = AIMLAnalyzer(_db_path)
    if has_app_context():
        current_app.config['AI_ML_ANALYZER'] = analyzer
    return analyzer


@main_bp.route('/ai_ml_system_status')
@login_required
def ai_ml_system_status():
    try:
        analyzer = _get_ai_ml_analyzer()
        data_summary = analyzer.get_data_summary()
        ml_status = analyzer.get_ml_models_status()
        return jsonify({'success': True, 'data_summary': data_summary, 'ml_status': ml_status})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@main_bp.route('/ai_ml_analysis', methods=['POST'])
@login_required
def perform_ai_ml_analysis():
    try:
        analyzer = _get_ai_ml_analyzer()
        data = request.get_json()
        user_query = data.get('query', '')

        if not user_query:
            return jsonify({'success': False, 'message': 'Пустой запрос'})

        analysis_result = analyzer.analyze_with_ai(user_query)

        return jsonify({
            'success': True,
            'analysis': analysis_result.get('analysis', 'Анализ выполнен'),
            'recommendations': analysis_result.get('recommendations', ''),
            'optimal_composition': analysis_result.get('optimal_composition', {})
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'Ошибка анализа: {str(e)}'})


@main_bp.route('/economics')
@login_required
def economics():
    uploaded_files = get_uploaded_files()
    return render_template('economics.html', segment='Экономическая часть', uploaded_files=uploaded_files)


@main_bp.route('/<path:path>.map')
def ignore_map_files(path):
    return '', 204


@main_bp.route('/favicon.ico')
def favicon():
    return '', 204


@main_bp.route('/health')
def health():
    """Быстрый healthcheck-эндпоинт для Docker, Nginx и мониторинга."""
    try:
        from app.database.database import get_db_connection
        conn_mgr = get_db_connection()
        conn = conn_mgr.get_connection() if hasattr(conn_mgr, 'get_connection') else None
        db_ok = True
        if conn:
            try:
                conn.execute("SELECT 1").fetchone()
            except Exception:
                db_ok = False
        return jsonify({
            'status': 'healthy',
            'database': 'connected' if db_ok else 'disconnected',
            'version': '2.0.0'
        }), 200
    except Exception as e:
        return jsonify({'status': 'unhealthy', 'error': str(e)}), 503
