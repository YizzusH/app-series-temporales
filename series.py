import re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from io import BytesIO
import holidays  # Librería para festivos fijos de Colombia

# Modelos estadísticos y Series Temporales
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error
from prophet import Prophet

# Configuración de la página
st.set_page_config(
    page_title="Forecasting & Time Series Analytics",
    layout="wide"
)

st.title("📈 Time Series Forecasting & Analytics Platform")
st.markdown(
    "Plataforma interactiva profesional de series temporales para planeación de la demanda: "
    "normalización automática de fechas y formatos numéricos, corrección de índices semanales ISO, "
    "intervalos de confianza blindados, Festivos de Colombia, Eventos Móviles, variables exógenas "
    "(numéricas y categóricas), análisis de impulso/freno de demanda, métricas S&OP (WMAPE y Bias) "
    "y trazabilidad de escenarios."
)


# ==========================================
# FUNCIONES DE LIMPIEZA Y NORMALIZACIÓN DE DATOS
# ==========================================
def parsear_fechas_robusto(serie):
    """
    Normaliza fechas en múltiples formatos (DD.MM.YYYY, DD/MM/YYYY, YYYY-MM-DD, seriales Excel).
    """
    if pd.api.types.is_datetime64_any_dtype(serie):
        return pd.to_datetime(serie, errors='coerce')

    if pd.api.types.is_numeric_dtype(serie):
        fechas_num = pd.to_datetime(serie, unit='D', origin='1899-12-30', errors='coerce')
        if fechas_num.notna().sum() > 0:
            return fechas_num

    s_str = serie.astype(str).str.strip()
    s_norm = s_str.str.replace(r'^(\d{1,2})\.(\d{1,2})\.(\d{2,4})$', r'\1/\2/\3', regex=True)

    formatos_comunes = ['%d/%m/%Y', '%d/%m/%y', '%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y', '%d-%m-%Y']
    fechas = pd.Series(pd.NaT, index=serie.index, dtype='datetime64[ns]')

    for fmt in formatos_comunes:
        pendientes = fechas.isna() & s_norm.notna() & (s_norm != '') & (s_norm.str.lower() != 'nan')
        if not pendientes.any():
            break
        parseadas = pd.to_datetime(s_norm.loc[pendientes], format=fmt, errors='coerce')
        fechas.loc[pendientes] = parseadas

    pendientes = fechas.isna() & s_str.notna() & (s_str != '') & (s_str.str.lower() != 'nan')
    if pendientes.any():
        fechas.loc[pendientes] = pd.to_datetime(s_str.loc[pendientes], format='mixed', dayfirst=True, errors='coerce')

    return fechas


def parsear_valores_robusto(serie):
    """
    Convierte columnas numéricas con coma decimal ('469,75'), miles ('1.234,56' o '1,234.56'),
    símbolos ('$', '%') y sufijos ('61,99K', '2,5M', '1B') a float limpio.
    """
    if pd.api.types.is_numeric_dtype(serie):
        return pd.to_numeric(serie, errors='coerce').astype(float)

    def _limpiar_celda(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float, np.number)):
            return float(val)

        txt = str(val).strip()
        if txt == '' or txt.lower() in {'nan', 'none', 'null', '-', 'n/a'}:
            return np.nan

        txt = txt.replace(' ', '').replace('$', '').replace('€', '').replace('%', '')

        multiplicador = 1.0
        match_sufijo = re.search(r'([kKmMbB])$', txt)
        if match_sufijo:
            suf = match_sufijo.group(1).upper()
            if suf == 'K':
                multiplicador = 1_000.0
            elif suf == 'M':
                multiplicador = 1_000_000.0
            elif suf == 'B':
                multiplicador = 1_000_000_000.0
            txt = txt[:-1]

        if ',' in txt and '.' in txt:
            if txt.rfind(',') > txt.rfind('.'):
                txt = txt.replace('.', '').replace(',', '.')
            else:
                txt = txt.replace(',', '')
        elif ',' in txt:
            if txt.count(',') > 1:
                txt = txt.replace(',', '')
            else:
                txt = txt.replace(',', '.')
        elif txt.count('.') > 1:
            txt = txt.replace('.', '')

        try:
            return float(txt) * multiplicador
        except ValueError:
            return np.nan

    return serie.apply(_limpiar_celda).astype(float)


# ==========================================
# FUNCIONES PARA FESTIVOS, EVENTOS Y EXÓGENAS
# ==========================================
def obtener_festivos_colombia(years):
    co_holidays = holidays.Colombia(years=years)
    list_holidays = []
    for date, name in co_holidays.items():
        list_holidays.append({
            'ds': pd.to_datetime(date),
            'holiday': name,
            'lower_window': 0,
            'upper_window': 0
        })
    return pd.DataFrame(list_holidays)


def construir_matriz_exog_calendario(ts_index, df_holidays):
    """
    Construye una columna indicadora ('es_festivo') alineada con ts_index
    para festivos y eventos móviles (incluyendo ventanas lower_window / upper_window).
    """
    exog_df = pd.DataFrame(index=pd.DatetimeIndex(ts_index))
    exog_df['es_festivo'] = 0.0

    if len(exog_df) == 0 or df_holidays is None or df_holidays.empty:
        return exog_df[['es_festivo']]

    fechas_impacto = set()
    for _, row in df_holidays.iterrows():
        if pd.isna(row.get('ds')):
            continue
        f_center = pd.to_datetime(row['ds']).normalize()
        lower = int(row.get('lower_window', 0) or 0)
        upper = int(row.get('upper_window', 0) or 0)
        for d_offset in range(lower, upper + 1):
            fechas_impacto.add((f_center + pd.Timedelta(days=d_offset)).date())

    if not fechas_impacto:
        return exog_df[['es_festivo']]

    idx = exog_df.index.sort_values()
    if len(idx) > 1:
        diffs = idx.to_series().diff().dropna()
        step = diffs.median() if not diffs.empty else pd.Timedelta(days=1)
    else:
        step = pd.Timedelta(days=1)

    for i, dt in enumerate(idx):
        dt_norm = pd.Timestamp(dt).normalize()
        if i + 1 < len(idx):
            next_dt = pd.Timestamp(idx[i + 1]).normalize()
            fin_ventana = next_dt - pd.Timedelta(days=1)
        else:
            fin_ventana = dt_norm + max(step, pd.Timedelta(days=1)) - pd.Timedelta(days=1)

        if fin_ventana < dt_norm:
            fin_ventana = dt_norm

        dias_rango = pd.date_range(start=dt_norm, end=fin_ventana, freq='D')
        if any(d.date() in fechas_impacto for d in dias_rango):
            exog_df.loc[dt, 'es_festivo'] = 1.0

    return exog_df[['es_festivo']]


def construir_matrices_exog_completas(
    df_raw,
    date_col,
    ts_index,
    future_index,
    selected_cols,
    incluir_festivos,
    df_holidays_co,
    freq_option,
    freq_code,
    start_date,
    end_date
):
    """
    Construye de forma generalizada exog_hist (alineada a ts_index) y exog_future
    (alineada a future_index) para cualquier archivo, frecuencia y tipo de variable:
      - Numéricas continuas -> agregación por media y proyección por último nivel.
      - Categóricas (texto o discretas de pocos niveles) -> One-Hot Encoding (drop_first=True)
        agregado por proporción (.mean()) por período y proyectado por proporción histórica.
    """
    partes_hist = []
    partes_fut = []
    es_dummy_col = []

    if incluir_festivos:
        cal_hist = construir_matriz_exog_calendario(ts_index, df_holidays_co)
        cal_fut = construir_matriz_exog_calendario(future_index, df_holidays_co)
        partes_hist.append(cal_hist)
        partes_fut.append(cal_fut)
        es_dummy_col.append(True)

    if selected_cols:
        fechas_raw = parsear_fechas_robusto(df_raw[date_col])
        base = pd.DataFrame({'_ds': fechas_raw}).dropna(subset=['_ds'])
        mask_rango = (base['_ds'].dt.date >= start_date) & (base['_ds'].dt.date <= end_date)
        base = base.loc[mask_rango].copy()

        for col in selected_cols:
            if col not in df_raw.columns or base.empty:
                continue

            raw_s = df_raw.loc[base.index, col]
            limpia_num = parsear_valores_robusto(raw_s)
            no_nulos_raw = raw_s.dropna()
            no_nulos_num = limpia_num.dropna()

            es_numerica = (
                len(no_nulos_raw) > 0
                and (len(no_nulos_num) / len(no_nulos_raw)) >= 0.75
                and no_nulos_num.nunique() > 2
            )

            if es_numerica:
                serie_tmp = pd.Series(limpia_num.values, index=base['_ds'])
                serie_tmp = serie_tmp.dropna().groupby(level=0).mean().sort_index()
                if serie_tmp.empty:
                    continue

                if freq_option == "Días":
                    agg_s = serie_tmp.asfreq('D').interpolate(method='linear').ffill().bfill()
                else:
                    agg_s = serie_tmp.resample(freq_code).mean().interpolate(method='linear').ffill().bfill()

                h_df = pd.DataFrame(index=pd.DatetimeIndex(ts_index))
                h_df[col] = agg_s.reindex(h_df.index).interpolate(method='linear').ffill().bfill().fillna(0.0)

                f_df = pd.DataFrame(index=pd.DatetimeIndex(future_index))
                ultimo_val = float(h_df[col].iloc[-1]) if len(h_df) > 0 else 0.0
                f_df[col] = ultimo_val

                partes_hist.append(h_df[[col]])
                partes_fut.append(f_df[[col]])
                es_dummy_col.append(False)
            else:
                # Categóricas con >= 2 categorías: One-Hot (drop_first=True) y proporción (.mean()) por período
                cat_s = raw_s.fillna("Sin_Dato").astype(str).str.strip()
                cat_s = cat_s.replace({'': 'Sin_Dato', 'nan': 'Sin_Dato', 'None': 'Sin_Dato'})

                dummies = pd.get_dummies(cat_s, prefix=col, drop_first=True, dtype=float)
                if dummies.empty:
                    continue

                dummies.index = base['_ds']
                dummies = dummies.groupby(level=0).mean().sort_index()

                if freq_option == "Días":
                    agg_d = dummies.asfreq('D').ffill().bfill().fillna(0.0)
                else:
                    agg_d = dummies.resample(freq_code).mean().interpolate(method='linear').ffill().bfill().fillna(0.0)

                h_df = agg_d.reindex(pd.DatetimeIndex(ts_index)).ffill().bfill().fillna(0.0)
                f_df = pd.DataFrame(
                    {c: float(h_df[c].mean()) for c in h_df.columns},
                    index=pd.DatetimeIndex(future_index)
                )

                partes_hist.append(h_df)
                partes_fut.append(f_df)
                es_dummy_col.extend([True] * len(h_df.columns))

    if not partes_hist:
        vacio_h = pd.DataFrame(index=pd.DatetimeIndex(ts_index))
        vacio_f = pd.DataFrame(index=pd.DatetimeIndex(future_index))
        return vacio_h, vacio_f, {}

    exog_h = pd.concat(partes_hist, axis=1).astype(float)
    exog_f = pd.concat(partes_fut, axis=1).astype(float)

    exog_h = exog_h.loc[:, ~exog_h.columns.duplicated()]
    exog_f = exog_f.reindex(columns=exog_h.columns, fill_value=0.0).astype(float)

    meta_cols = dict(zip(exog_h.columns, es_dummy_col))
    return exog_h, exog_f, meta_cols


def calcular_impacto_exogenas(y_series, exog_df, meta_cols):
    """
    Estima el efecto direccional y el peso proporcional (%) de cada variable exógena
    sobre la serie objetivo usando un ajuste SARIMAX con covariables.
    Usa efecto estandarizado (coef * std(X)) para comparar variables en distintas escalas.
    """
    if exog_df is None or exog_df.empty or len(y_series) < 8:
        return pd.DataFrame(), []

    cols_validas = [c for c in exog_df.columns if exog_df[c].std(ddof=0) > 1e-9]
    cols_constantes = [c for c in exog_df.columns if c not in cols_validas]

    if not cols_validas:
        return pd.DataFrame(), cols_constantes

    X = exog_df[cols_validas].copy()
    y = pd.Series(y_series.values, index=X.index, dtype=float)

    try:
        mod = SARIMAX(
            y,
            exog=X,
            order=(1, 0, 0),
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False)

        filas = []
        for col in cols_validas:
            param_name = f"x1.{col}" if f"x1.{col}" in mod.params.index else col
            coef = float(mod.params.get(param_name, 0.0))
            desv_x = float(X[col].std(ddof=0))
            efecto_est = coef * desv_x

            if efecto_est > 1e-6:
                accion = "Jalona (+)"
            elif efecto_est < -1e-6:
                accion = "Frena (-)"
            else:
                accion = "Neutro (~0)"

            tipo_var = "Categórica / Indicadora" if meta_cols.get(col, False) else "Numérica"
            filas.append({
                "Variable": col,
                "Tipo": tipo_var,
                "Coeficiente (β)": coef,
                "Efecto Estandarizado": efecto_est,
                "Magnitud": abs(efecto_est),
                "Dirección": accion
            })

        df_imp = pd.DataFrame(filas)
        total_mag = df_imp["Magnitud"].sum()
        if total_mag > 0:
            df_imp["Peso Proporcional (%)"] = (df_imp["Magnitud"] / total_mag) * 100.0
        else:
            df_imp["Peso Proporcional (%)"] = 0.0

        df_imp = df_imp.sort_values(by="Peso Proporcional (%)", ascending=False).reset_index(drop=True)
        return (
            df_imp[["Variable", "Tipo", "Dirección", "Peso Proporcional (%)", "Efecto Estandarizado", "Coeficiente (β)"]],
            cols_constantes
        )
    except BaseException:
        return pd.DataFrame(), cols_constantes


# Función para modelar demanda intermitente (Croston) con intervalo blindado
def croston_forecast(series, extra_periods):
    data = series.values
    d = np.asarray(data, dtype=float)
    cols = len(d)
    z = np.zeros(cols)
    p = np.zeros(cols)
    alpha = 0.1
    p_count = 1

    first_non_zero = np.argmax(d > 0)
    if d[first_non_zero] == 0:
        return np.zeros(extra_periods), np.zeros(extra_periods), np.zeros(extra_periods)

    z[0] = d[first_non_zero]
    p[0] = 1

    for i in range(1, cols):
        if d[i] > 0:
            z[i] = alpha * d[i] + (1 - alpha) * z[i - 1]
            p[i] = alpha * p_count + (1 - alpha) * p[i - 1]
            p_count = 1
        else:
            z[i] = z[i - 1]
            p[i] = p[i - 1]
            p_count += 1

    f = z[-1] / p[-1] if p[-1] != 0 else 0
    forecast_vals = np.full(extra_periods, f)

    std_err = np.std(d) if len(d) > 1 else 1.0
    ci_factor = np.minimum(
        1.96 * std_err * np.sqrt(np.arange(1, extra_periods + 1)),
        np.abs(forecast_vals) * 0.5
    )

    lower_vals = forecast_vals - ci_factor
    upper_vals = forecast_vals + ci_factor
    return forecast_vals, lower_vals, upper_vals


# ==========================================
# 1. CARGA DE DATOS Y CONFIGURACIÓN
# ==========================================
st.sidebar.header("1. Carga de Archivo")
uploaded_file = st.sidebar.file_uploader(
    "Cargar archivo CSV o Excel", type=["csv", "xlsx"]
)

if uploaded_file:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📋 Vista Previa y Validación de Formatos")
    col_a, col_b = st.columns([1.2, 1.8])

    with col_a:
        date_col = st.selectbox("Selecciona la columna de Fecha:", df.columns)
        value_col = st.selectbox(
            "Selecciona la columna Objetivo (Valor/Ventas):",
            [c for c in df.columns if c != date_col]
        )

    df_trabajo = df[[date_col, value_col]].copy()
    total_filas_raw = len(df_trabajo)

    df_trabajo['_fecha_limpia'] = parsear_fechas_robusto(df_trabajo[date_col])
    df_trabajo['_valor_limpio'] = parsear_valores_robusto(df_trabajo[value_col])

    fechas_invalidas = int(df_trabajo['_fecha_limpia'].isna().sum())
    valores_invalidos = int(df_trabajo['_valor_limpio'].isna().sum())

    df_clean = (
        df_trabajo[['_fecha_limpia', '_valor_limpio']]
        .dropna()
        .rename(columns={'_fecha_limpia': date_col, '_valor_limpio': value_col})
        .sort_values(by=date_col)
    )

    with col_b:
        st.dataframe(df.head(), use_container_width=True)
        if fechas_invalidas == 0 and valores_invalidos == 0:
            st.success(
                f"✅ **Validación de Formato Exitosa:** {len(df_clean)} registros convertidos "
                f"correctamente a Fecha (`datetime`) y Valor numérico (`float`)."
            )
        else:
            st.warning(
                f"⚠️ **Saneamiento Aplicado:** De {total_filas_raw} filas, se conservaron **{len(df_clean)}** válidas "
                f"(se descartaron {fechas_invalidas} fechas no reconocidas y {valores_invalidos} valores no numéricos)."
            )

    if df_clean.empty:
        st.error("❌ No quedaron registros válidos tras revisar el formato de fecha y valor. Verifica las columnas seleccionadas.")
        st.stop()

    min_date_found = df_clean[date_col].min().date()
    max_date_found = df_clean[date_col].max().date()

    # ==========================================
    # CONTROLES SIDEBAR: FECHAS Y FRECUENCIA
    # ==========================================
    st.sidebar.markdown("---")
    st.sidebar.header("2. Rango de Fechas (Longitud de la Serie)")

    start_date, end_date = st.sidebar.date_input(
        "Seleccionar rango de fechas (DD/MM/AAAA):",
        value=(min_date_found, max_date_found),
        min_value=min_date_found,
        max_value=max_date_found,
        format="DD/MM/YYYY"
    )

    st.sidebar.markdown("---")
    st.sidebar.header("3. Configuración del Pronóstico")

    freq_option = st.sidebar.selectbox(
        "Frecuencia de la serie:",
        options=["Días", "Semanas", "Meses", "Años"],
        index=2
    )

    agg_option = st.sidebar.selectbox(
        "Método de agregación por período:",
        options=["Suma (Ventas / Unidades / Volumen)", "Promedio (Precios / Cotizaciones / Tasas)"],
        index=0
    )
    usar_promedio = agg_option.startswith("Promedio")

    freq_map = {"Días": "D", "Semanas": "W-MON", "Meses": "MS", "Años": "YS"}
    freq_code = freq_map[freq_option]

    if freq_option == "Días":
        date_format_str = '%d/%m/%Y'
        period_seasonal = 7
    elif freq_option == "Semanas":
        date_format_str = '%Y-S%V'
        period_seasonal = 52
    elif freq_option == "Meses":
        date_format_str = '%m/%Y'
        period_seasonal = 12
    else:
        date_format_str = '%Y'
        period_seasonal = 1

    def etiquetar(valores):
        idx = pd.DatetimeIndex(valores)
        if freq_option == "Semanas":
            iso = idx.isocalendar()
            return [f"{int(a)}-S{int(s):02d}" for a, s in zip(iso['year'], iso['week'])]
        return list(idx.strftime(date_format_str))

    horizon = st.sidebar.number_input(
        "Períodos a pronosticar hacia el futuro:",
        min_value=1, max_value=365, value=8, step=1
    )

    # ==========================================
    # 4. MÓDULO DE EVENTOS Y VARIABLES EXÓGENAS
    # ==========================================
    st.sidebar.markdown("---")
    st.sidebar.header("4. Eventos y Variables Exógenas (Opcional)")

    incluir_festivos_exog = st.sidebar.checkbox(
        "Incluir festivos de Colombia / eventos en SARIMAX", value=False
    )

    candidatas_exog = [c for c in df.columns if c not in {date_col, value_col}]
    selected_exog_cols = st.sidebar.multiselect(
        "Selecciona variables exógenas (numéricas o texto):",
        options=candidatas_exog,
        default=[]
    )

    activar_eventos = st.sidebar.checkbox(
        "Incluir eventos móviles o estacionales personalizados", value=False
    )

    df_moviles = []
    if activar_eventos:
        st.sidebar.info("Configura un evento especial o rango móvil de impacto:")
        nombre_evento = st.sidebar.text_input(
            "Nombre del Evento (ej. Semana_Santa, Fin_de_ano):", "Semana_Santa"
        )
        fecha_evento = st.sidebar.date_input(
            "Fecha central del evento (DD/MM/AAAA):",
            value=min_date_found,
            format="DD/MM/YYYY"
        )
        window_pre = st.sidebar.slider("Días previos de impacto (- días):", 0, 10, 2)
        window_post = st.sidebar.slider("Días posteriores de impacto (+ días):", 0, 10, 2)

        if st.sidebar.button("➕ Agregar Evento al Modelo"):
            if 'eventos_lista' not in st.session_state:
                st.session_state['eventos_lista'] = []
            st.session_state['eventos_lista'].append({
                'ds': pd.to_datetime(fecha_evento),
                'holiday': nombre_evento,
                'lower_window': -window_pre,
                'upper_window': window_post
            })
            st.sidebar.success(f"¡Evento '{nombre_evento}' agregado correctamente!")

        if 'eventos_lista' in st.session_state and len(st.session_state['eventos_lista']) > 0:
            st.sidebar.write("📌 **Eventos Activos:**")
            for idx, ev in enumerate(st.session_state['eventos_lista']):
                st.sidebar.text(f"- {ev['holiday']} ({ev['ds'].strftime('%d/%m/%Y')})")
            if st.sidebar.button("🗑️ Limpiar Eventos"):
                st.session_state['eventos_lista'] = []
                st.rerun()

        if 'eventos_lista' in st.session_state:
            df_moviles = st.session_state['eventos_lista']

    # Filtrar serie por el rango de fechas seleccionado
    mask = (df_clean[date_col].dt.date >= start_date) & (df_clean[date_col].dt.date <= end_date)
    ts_filtered = df_clean.loc[mask].copy()

    if usar_promedio:
        ts_filtered = ts_filtered.groupby(date_col, as_index=True)[[value_col]].mean().sort_index()
    else:
        ts_filtered = ts_filtered.groupby(date_col, as_index=True)[[value_col]].sum().sort_index()

    agg_label = "promedio" if usar_promedio else "suma"

    if freq_option == "Días":
        ts_data = ts_filtered.asfreq('D').ffill().bfill().sort_index()
        imputation_msg = "Sistemática Diaria: Días faltantes imputados mediante continuidad natural (sin ceros artificiales)."
    elif freq_option == "Semanas":
        resampler = ts_filtered.resample('W-MON', label='left', closed='left')
        ts_data = resampler.mean() if usar_promedio else resampler.sum()
        if not usar_promedio:
            _ini, _fin = ts_filtered.index.min(), ts_filtered.index.max()
            if len(ts_data) > 2 and ts_data.index[0] < _ini:
                ts_data = ts_data.iloc[1:]
            if len(ts_data) > 2 and ts_data.index[-1] + pd.Timedelta(days=6) > _fin:
                ts_data = ts_data.iloc[:-1]
        imputation_msg = f"Sistemática Semanal (lunes a domingo): consolidada por {agg_label} semanal."
    elif freq_option == "Años":
        resampler = ts_filtered.resample('YS')
        ts_data = (resampler.mean() if usar_promedio else resampler.sum()).sort_index()
        imputation_msg = f"Sistemática Anual: Valores consolidados por {agg_label} anual."
    else:
        resampler = ts_filtered.resample(freq_code)
        ts_data = (resampler.mean() if usar_promedio else resampler.sum()).sort_index()
        imputation_msg = f"Sistemática Agrupada ({freq_option}): Valores consolidados por {agg_label}."

    ts_data = ts_data.dropna(subset=[value_col])

    if len(ts_data) < 2:
        st.warning(
            f"⚠️ Solo se obtuvo **{len(ts_data)}** período tras filtrar ({start_date} a {end_date}) "
            f"y agrupar por **{freq_option}**. Revisa el rango de fechas en la barra lateral "
            f"(fechas válidas en archivo: {min_date_found} a {max_date_found}) o cambia la frecuencia."
        )

    años_serie = list(range(start_date.year, end_date.year + 2))
    df_holidays_co = obtener_festivos_colombia(años_serie)

    if len(df_moviles) > 0:
        df_moviles_pd = pd.DataFrame(df_moviles)
        df_holidays_co = pd.concat([df_holidays_co, df_moviles_pd], ignore_index=True)

    # ==========================================
    # 2. DETECCIÓN Y TRATAMIENTO INTERACTIVO DE ANOMALÍAS (FASE 2)
    # ==========================================
    st.markdown("---")
    st.header("🚨 Detección y Tratamiento de Anomalías (Isolation Forest)")

    ts_data['serie_original'] = pd.to_numeric(ts_data[value_col], errors='coerce').astype(float)
    ts_data[value_col] = ts_data['serie_original'].copy()

    if len(ts_data) >= 4:
        n_anom = max(1, int(np.ceil(len(ts_data) * 0.05)))
        contam = min(0.5, max(0.01, n_anom / len(ts_data)))
        iso_model = IsolationForest(contamination=contam, random_state=42)
        ts_data['anomalia'] = iso_model.fit_predict(ts_data[['serie_original']])
    else:
        ts_data['anomalia'] = 1

    tratamiento_opcion = st.radio(
        "Selecciona cómo tratar las anomalías detectadas (se aplicará a toda la serie y a los modelos):",
        options=[
            "Dejar intactos (Sin tratamiento)",
            "Suavizar / Interpolar (Reemplazar por valores vecinos)",
            "Recortar extremos (Capping por percentiles)"
        ],
        horizontal=True
    )

    mask_anom = ts_data['anomalia'] == -1
    tratamiento_msg = "Sin Tratamiento: Se conservan los valores originales de la serie."

    if tratamiento_opcion == "Suavizar / Interpolar (Reemplazar por valores vecinos)":
        if mask_anom.any():
            ts_data.loc[mask_anom, value_col] = np.nan
            ts_data[value_col] = (
                ts_data[value_col]
                .interpolate(method='linear')
                .bfill()
                .ffill()
            )
        tratamiento_msg = (
            f"Suavizar / Interpolar: se interpolaron {int(mask_anom.sum())} "
            "anomalías detectadas con sus valores vecinos."
        )
    elif tratamiento_opcion == "Recortar extremos (Capping por percentiles)":
        p_inf = ts_data['serie_original'].quantile(0.05)
        p_sup = ts_data['serie_original'].quantile(0.95)
        if mask_anom.any():
            ts_data.loc[mask_anom & (ts_data[value_col] < p_inf), value_col] = p_inf
            ts_data.loc[mask_anom & (ts_data[value_col] > p_sup), value_col] = p_sup
        tratamiento_msg = (
            f"Recortar extremos (Capping): anomalías ajustadas a percentiles "
            f"5% ({p_inf:.2f}) y 95% ({p_sup:.2f})."
        )

    st.caption(f"🛠️ {tratamiento_msg}")

    fig_anom = go.Figure()

    if tratamiento_opcion != "Dejar intactos (Sin tratamiento)":
        fig_anom.add_trace(go.Scatter(
            x=ts_data.index,
            y=ts_data['serie_original'],
            mode='lines',
            name='Serie Original (Sin tratar)',
            line=dict(color='gray', width=1.5, dash='dot'),
            opacity=0.75
        ))

    fig_anom.add_trace(go.Scatter(
        x=ts_data.index,
        y=ts_data[value_col],
        mode='lines',
        name='Serie Tratada / Activa',
        line=dict(color='#1d4ed8', width=2.2)
    ))

    anom_points = ts_data[mask_anom]
    fig_anom.add_trace(go.Scatter(
        x=anom_points.index,
        y=anom_points['serie_original'],
        mode='markers',
        name='Anomalía Detectada (Original)',
        marker=dict(color='red', size=8)
    ))

    fig_anom.update_layout(
        title=f"Comparativa de Anomalías ({tratamiento_opcion})",
        xaxis_title=f"Fecha ({freq_option})",
        yaxis_title="Valor/Ventas",
        template="plotly_white"
    )
    st.plotly_chart(fig_anom, use_container_width=True)

    if mask_anom.any():
        df_resumen_anom = pd.DataFrame({
            "Fecha": anom_points.index.strftime(date_format_str),
            "Valor Original": anom_points['serie_original'].values,
            "Valor Tratado": ts_data.loc[mask_anom, value_col].values,
        })
        df_resumen_anom["Diferencia"] = df_resumen_anom["Valor Tratado"] - df_resumen_anom["Valor Original"]
        with st.expander("📋 Ver detalle de puntos anómalos detectados", expanded=False):
            st.dataframe(df_resumen_anom, use_container_width=True, hide_index=True)

    # Fechas futuras y matrices exógenas alineadas (solo activas si el usuario las elige)
    last_date = ts_data.index.max() if len(ts_data) > 0 else pd.Timestamp.today()
    future_dates = pd.date_range(start=last_date, periods=horizon + 1, freq=freq_code)[1:]

    df_exog_completo, df_exog_futuro, meta_exog_cols = construir_matrices_exog_completas(
        df_raw=df,
        date_col=date_col,
        ts_index=ts_data.index,
        future_index=future_dates,
        selected_cols=selected_exog_cols,
        incluir_festivos=incluir_festivos_exog,
        df_holidays_co=df_holidays_co,
        freq_option=freq_option,
        freq_code=freq_code,
        start_date=start_date,
        end_date=end_date
    )

    # ==========================================
    # 3. DIAGNÓSTICO Y ESTADÍSTICA DESCRIPTIVA
    # ==========================================
    st.markdown("---")
    st.header("📊 Estadística Descriptiva y Diagnóstico")
    st.info(f"ℹ️ **Lógica Aplicada:** {imputation_msg}")

    zero_count = (ts_data[value_col] == 0).sum()

    col_s1, col_s2, col_s3, col_s4, col_s5 = st.columns(5)
    col_s1.metric("Períodos Analizados", len(ts_data))
    col_s2.metric("Períodos con Venta Cero", zero_count)
    col_s3.metric("Festivos Registrados", len(df_holidays_co))
    col_s4.metric("Promedio por Período", f"{ts_data[value_col].mean():.2f}")
    col_s5.metric("Venta Máxima", f"{ts_data[value_col].max():.2f}")

    # ==========================================
    # 4. MÓDULO DE ANÁLISIS ESTADÍSTICO Y GRÁFICOS ESTACIONALES
    # ==========================================
    st.markdown("---")
    st.header("🔬 Análisis Estadístico Avanzado y Gráficos Estacionales")

    if freq_option != "Años":
        try:
            df_seasonal_plot = ts_data.copy()
            if freq_option == "Semanas":
                iso_c = df_seasonal_plot.index.isocalendar()
                df_seasonal_plot['Year'] = iso_c.year
                df_seasonal_plot['Period'] = iso_c.week
            else:
                df_seasonal_plot['Year'] = df_seasonal_plot.index.year
                df_seasonal_plot['Period'] = df_seasonal_plot.index.month if freq_option in [
                    "Meses", "Días"
                ] else 1

            pivot_seasonal = df_seasonal_plot.pivot_table(
                index='Period', columns='Year', values=value_col
            ).sort_index()

            fig_seasonal = go.Figure()
            years_list = sorted(pivot_seasonal.columns)
            max_year = years_list[-1] if len(years_list) > 0 else None
            total_prev = max(1, len(years_list) - 1)

            for idx, year in enumerate(years_list):
                if year == max_year:
                    line_color = '#1d4ed8'
                    line_width = 3
                    opacity = 1.0
                else:
                    shade = int(200 - (idx / total_prev) * 90) if total_prev > 0 else 150
                    line_color = f'rgb({shade}, {shade}, {shade})'
                    line_width = 1.5
                    opacity = 0.7

                fig_seasonal.add_trace(go.Scatter(
                    x=pivot_seasonal.index,
                    y=pivot_seasonal[year],
                    mode='lines',
                    name=str(year),
                    line=dict(color=line_color, width=line_width),
                    opacity=opacity
                ))

            fig_seasonal.update_layout(
                title=f"Gráfico Estacional Superpuesto ({freq_option} por Ciclo - Destacando {max_year})",
                xaxis_title="Período del Ciclo",
                yaxis_title="Valor / Ventas",
                height=450,
                template="plotly_white"
            )
            st.plotly_chart(fig_seasonal, use_container_width=True)
        except Exception as e:
            st.info(f"Nota en gráfico estacional: {e}")
    else:
        n_anios = len(ts_data)
        min_requerido = 6
        if n_anios < min_requerido:
            st.warning(
                f"⚠️ **Alerta de Suficiencia Histórica (Frecuencia Anual):** Actualmente la serie cuenta con **{n_anios} años** registrados. "
                f"Se requieren **al menos {min_requerido} años** (idealmente de 6 a 10) para visualizar patrones estacionales o tendencias anuales robustas sin comprometer la precisión estadística."
            )
        else:
            st.info(
                f"ℹ️ Frecuencia anual activa con {n_anios} años registrados. El gráfico estacional superpuesto se omite al ser una vista de agregación anual."
            )

    try:
        if len(ts_data) >= 2 * period_seasonal and period_seasonal > 1:
            decomposition = seasonal_decompose(
                ts_data[value_col].sort_index(),
                model='additive',
                period=period_seasonal
            )

            fig_decomp = make_subplots(
                rows=4,
                cols=1,
                shared_xaxes=True,
                subplot_titles=('Serie Activa', 'Tendencia', 'Estacionalidad', 'Residuo (Aleatorio)')
            )

            x_dates = ts_data.index
            fig_decomp.add_trace(go.Scatter(x=x_dates, y=decomposition.observed, mode='lines', name='Observada'), row=1, col=1)
            fig_decomp.add_trace(go.Scatter(x=x_dates, y=decomposition.trend, mode='lines', name='Tendencia'), row=2, col=1)
            fig_decomp.add_trace(go.Scatter(x=x_dates, y=decomposition.seasonal, mode='lines', name='Estacionalidad'), row=3, col=1)
            fig_decomp.add_trace(go.Scatter(x=x_dates, y=decomposition.resid, mode='markers', name='Residuo'), row=4, col=1)

            fig_decomp.update_layout(
                height=700,
                title_text="Descomposición Clásica Aditiva de la Serie Temporal",
                showlegend=False,
                template="plotly_white"
            )
            st.plotly_chart(fig_decomp, use_container_width=True)
        else:
            st.info("ℹ️ La serie es demasiado corta para la descomposición estacional clásica (se requieren al menos 2 ciclos completos).")
    except BaseException:
        pass

    # C. Pruebas de Estacionariedad, ACF y Resumen Estacional Condicional (Fase 3)
    col_stat1, col_stat2 = st.columns(2)
    series_vals = ts_data[value_col].dropna()
    es_estacionaria = False
    adf_pvalue = None
    adf_stat = None

    with col_stat1:
        st.subheader("🧪 Pruebas de Estacionariedad")
        if len(series_vals) > 5:
            adf_result = adfuller(series_vals)
            adf_stat = adf_result[0]
            adf_pvalue = adf_result[1]
            st.markdown("**Test Dickey-Fuller Aumentado (ADF):**")
            st.write(f"- Estadístico ADF: `{adf_stat:.4f}`")
            st.write(f"- p-valor: `{adf_pvalue:.4f}`")
            if adf_pvalue < 0.05:
                es_estacionaria = True
                st.success("✅ **ADF:** Serie **Estacionaria**.")
            else:
                st.warning("⚠️ **ADF:** Serie **No Estacionaria**.")

    with col_stat2:
        st.subheader("📉 Autocorrelación (ACF)")
        try:
            nlags_val = min(10, len(series_vals) // 2 - 1)
            if nlags_val > 1:
                lag_acf = acf(series_vals, nlags=nlags_val)
                fig_ac = go.Figure()
                fig_ac.add_trace(go.Bar(y=lag_acf, name='ACF'))
                fig_ac.update_layout(
                    title="Gráfico de Autocorrelación (ACF)",
                    xaxis_title="Rezago (Lag)",
                    yaxis_title="Coeficiente",
                    height=300,
                    template="plotly_white"
                )
                st.plotly_chart(fig_ac, use_container_width=True)
        except BaseException:
            pass

    notacion_sarima = "No aplica (Serie no estacionaria o insuficiente)"
    fuerza_estacional_txt = "No evaluada"

    if es_estacionaria:
        st.markdown("---")
        st.subheader("🧭 Diagnóstico Estructural y Resumen Estacional")

        fuerza_estacional_txt = "No aplica (frecuencia anual o serie corta)"
        fuerza_tendencia_txt = "No aplica (frecuencia anual o serie corta)"
        fuerza_estacional_val = None

        if len(series_vals) >= 2 * period_seasonal and period_seasonal > 1:
            try:
                decomp_diag = seasonal_decompose(
                    series_vals.sort_index(),
                    model='additive',
                    period=period_seasonal
                )
                resid_clean = decomp_diag.resid.dropna()
                seas_clean = decomp_diag.seasonal.loc[resid_clean.index]
                trend_clean = decomp_diag.trend.loc[resid_clean.index]

                var_r = np.var(resid_clean)
                var_sr = np.var(seas_clean + resid_clean)
                var_tr = np.var(trend_clean + resid_clean)

                fuerza_estacional_val = max(0.0, 1.0 - (var_r / var_sr)) if var_sr > 0 else 0.0
                fuerza_tendencia_val = max(0.0, 1.0 - (var_r / var_tr)) if var_tr > 0 else 0.0

                if fuerza_estacional_val >= 0.65:
                    nivel_ciclo = "Fuerte"
                elif fuerza_estacional_val >= 0.30:
                    nivel_ciclo = "Moderada"
                else:
                    nivel_ciclo = "Débil"

                fuerza_estacional_txt = f"{fuerza_estacional_val * 100:.1f}% ({nivel_ciclo})"
                fuerza_tendencia_txt = f"{fuerza_tendencia_val * 100:.1f}%"
            except BaseException:
                pass

        d_order = 0
        if period_seasonal > 1:
            tiene_ciclo_fuerte = (fuerza_estacional_val is not None and fuerza_estacional_val >= 0.30)
            P_order = 1 if tiene_ciclo_fuerte else 0
            D_order = 0
            Q_order = 1 if tiene_ciclo_fuerte else 0
            notacion_sarima = f"(1, {d_order}, 1) × ({P_order}, {D_order}, {Q_order})_{period_seasonal}"
        else:
            notacion_sarima = f"(1, {d_order}, 1) (Sin componente estacional)"

        col_d1, col_d2, col_d3 = st.columns(3)
        col_d1.metric("Notación Estructural Sugerida", notacion_sarima)
        col_d2.metric(f"Fuerza de Ciclos (s = {period_seasonal})", fuerza_estacional_txt)
        col_d3.metric("Fuerza de Tendencia", fuerza_tendencia_txt)

        st.info(
            f"📌 **Lectura Técnica:** Al ser estacionaria ($p = {adf_pvalue:.4f} < 0.05$), "
            f"la serie no requiere diferenciación ordinaria ($d = 0$) para estabilizar su media. "
            f"Con frecuencia **{freq_option}** ($s = {period_seasonal}$), la estructura de referencia es "
            f"**{notacion_sarima}** y la intensidad estacional observada es **{fuerza_estacional_txt}**."
        )

    # ==========================================
    # 4B. IMPACTO Y PESO PROPORCIONAL DE EXÓGENAS (SOLO SI HAY EXÓGENAS ACTIVAS)
    # ==========================================
    df_impacto = pd.DataFrame(columns=["Variable", "Tipo", "Dirección", "Peso Proporcional (%)", "Efecto Estandarizado", "Coeficiente (β)"])

    if not df_exog_completo.empty:
        st.markdown("---")
        st.header("⚖️ Peso Proporcional e Impacto de Variables (¿Qué Jalona o Frena la Demanda?)")

        df_impacto, cols_constantes = calcular_impacto_exogenas(
            ts_data[value_col], df_exog_completo, meta_exog_cols
        )

        if cols_constantes:
            st.caption(
                f"ℹ️ Columnas omitidas por variabilidad nula (constantes) en el período/frecuencia elegida: "
                f"`{', '.join(cols_constantes)}`"
            )

        if not df_impacto.empty:
            top_var = df_impacto.iloc[0]
            st.success(
                f"🎯 **Variable de Mayor Peso:** **{top_var['Variable']}** con un **{top_var['Peso Proporcional (%)']:.1f}%** "
                f"del impacto relativo — **{top_var['Dirección']}**."
            )

            col_imp1, col_imp2 = st.columns([1.3, 1.7])

            with col_imp1:
                st.dataframe(
                    df_impacto.style.format({
                        "Peso Proporcional (%)": "{:.1f}%",
                        "Efecto Estandarizado": "{:+.2f}",
                        "Coeficiente (β)": "{:+.4f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

            with col_imp2:
                colores_imp = [
                    "#16a34a" if "Jalona" in d else ("#dc2626" if "Frena" in d else "#64748b")
                    for d in df_impacto["Dirección"]
                ]
                fig_imp = go.Figure()
                fig_imp.add_trace(go.Bar(
                    y=df_impacto["Variable"][::-1],
                    x=df_impacto["Peso Proporcional (%)"][::-1],
                    orientation='h',
                    marker_color=colores_imp[::-1],
                    text=[
                        f"{p:.1f}% ({dir_txt})"
                        for p, dir_txt in zip(df_impacto["Peso Proporcional (%)"][::-1], df_impacto["Dirección"][::-1])
                    ],
                    textposition='auto'
                ))
                fig_imp.update_layout(
                    title="Peso Proporcional (%) y Dirección de Impacto sobre la Demanda",
                    xaxis_title="Peso Proporcional del Impacto (%)",
                    yaxis_title="Variable / Factor",
                    height=max(280, 60 * len(df_impacto)),
                    template="plotly_white"
                )
                st.plotly_chart(fig_imp, use_container_width=True)

            st.caption(
                "💡 **Interpretación:** El peso proporcional se calcula sobre el efecto estandarizado (`β × desviación estándar de X`) "
                "para comparar variables numéricas y categóricas en una escala común. Verde = **Jalona (+)**; Rojo = **Frena (-)**."
            )
        else:
            st.info(
                "ℹ️ Las variables exógenas activas no tienen suficiente variabilidad en el rango seleccionado para estimar su peso relativo."
            )

    # ==========================================
    # 5. EVALUACIÓN Y PRONÓSTICO (SPLIT 80/20 + KPIs S&OP)
    # ==========================================
    st.markdown("---")
    st.header(f"⚙️ Evaluación de Modelos y Proyección Futura ({horizon} {freq_option})")

    train_size = max(3, int(len(ts_data) * 0.8))
    train, test = ts_data.iloc[:train_size], ts_data.iloc[train_size:]

    st.info(
        f"Histórico de Entrenamiento (80%): **{train.index.min().strftime(date_format_str)}** "
        f"a **{train.index.max().strftime(date_format_str)}** ({len(train)} obs)"
    )
    if len(test) > 0:
        st.info(
            f"Muestra Test de Validación (20%): **{test.index.min().strftime(date_format_str)}** "
            f"a **{test.index.max().strftime(date_format_str)}** ({len(test)} obs)"
        )

    val_forecasts = {}
    val_forecasts['Naive'] = (
        np.repeat(train[value_col].iloc[-1], len(test))
        if len(test) > 0
        else np.array([train[value_col].iloc[-1]])
    )

    if len(test) > 0:
        try:
            hw_model = ExponentialSmoothing(train[value_col], trend='add', seasonal=None).fit()
            val_forecasts['Holt-Winters'] = hw_model.forecast(len(test))
        except BaseException:
            val_forecasts['Holt-Winters'] = val_forecasts['Naive']

        try:
            usar_exog_sarimax = not df_exog_completo.empty
            exog_train = df_exog_completo.iloc[:train_size] if usar_exog_sarimax else None
            exog_test = df_exog_completo.iloc[train_size:] if usar_exog_sarimax else None

            ari_model = SARIMAX(
                train[value_col],
                exog=exog_train,
                order=(1, 1, 1),
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False)
            val_forecasts['ARIMA'] = ari_model.forecast(steps=len(test), exog=exog_test)
        except BaseException:
            val_forecasts['ARIMA'] = val_forecasts['Naive']

        try:
            croston_val, _, _ = croston_forecast(train[value_col], len(test))
            val_forecasts['Croston'] = croston_val
        except BaseException:
            val_forecasts['Croston'] = val_forecasts['Naive']

        try:
            prophet_df = train.reset_index().rename(columns={date_col: 'ds', value_col: 'y'})
            m_val = Prophet(
                yearly_seasonality=(freq_option != "Años"),
                weekly_seasonality=(freq_option == "Días"),
                daily_seasonality=False,
                holidays=df_holidays_co if freq_option != "Años" else None
            )
            m_val.fit(prophet_df)
            future_val = pd.DataFrame({'ds': test.index})
            p_val = m_val.predict(future_val)
            val_forecasts['Prophet (Con Eventos)'] = p_val['yhat'].values
        except BaseException:
            val_forecasts['Prophet (Con Eventos)'] = val_forecasts['Naive']

        metrics_list = []
        for model_name, f_val in val_forecasts.items():
            f_arr = np.asarray(f_val, dtype=float)
            y_true = test[value_col].values.astype(float)

            rmse = np.sqrt(mean_squared_error(y_true, f_arr))
            mae = mean_absolute_error(y_true, f_arr)

            non_zero = y_true != 0
            mape = (
                np.mean(np.abs((y_true[non_zero] - f_arr[non_zero]) / y_true[non_zero])) * 100
                if np.any(non_zero)
                else 0.0
            )

            suma_real = np.sum(y_true)
            wmape = (np.sum(np.abs(y_true - f_arr)) / suma_real) * 100 if suma_real != 0 else 0.0
            bias_pct = (np.sum(f_arr - y_true) / suma_real) * 100 if suma_real != 0 else 0.0

            if bias_pct > 2.0:
                tendencia_sesgo = "Sobreestima (+)"
            elif bias_pct < -2.0:
                tendencia_sesgo = "Subestima (-)"
            else:
                tendencia_sesgo = "Equilibrado (~0%)"

            metrics_list.append({
                "Modelo": model_name,
                "RMSE": rmse,
                "MAE": mae,
                "MAPE (%)": mape,
                "WMAPE (%)": wmape,
                "Bias (%)": bias_pct,
                "Dirección Sesgo": tendencia_sesgo
            })

        df_metrics = pd.DataFrame(metrics_list).sort_values(by="RMSE").reset_index(drop=True)
        best_model_name = df_metrics.iloc[0]["Modelo"]
        best_wmape = df_metrics.iloc[0]["WMAPE (%)"]
        best_bias = df_metrics.iloc[0]["Bias (%)"]

        st.subheader("📊 Métricas de Error y Desempeño S&OP (Muestra de Prueba Test)")

        def resaltar_menor_sesgo(col):
            min_abs = col.abs().min()
            return ['background-color: #dbeafe' if abs(v) == min_abs else '' for v in col]

        st.dataframe(
            df_metrics.style
            .highlight_min(axis=0, subset=["RMSE", "MAE", "MAPE (%)", "WMAPE (%)"], color="#dcfce7")
            .apply(resaltar_menor_sesgo, subset=["Bias (%)"])
            .format({
                "RMSE": "{:.2f}",
                "MAE": "{:.2f}",
                "MAPE (%)": "{:.2f}%",
                "WMAPE (%)": "{:.2f}%",
                "Bias (%)": "{:+.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )
        st.caption(
            "💡 **Guía S&OP:** **WMAPE** pondera el error por volumen real (ideal ante ceros o escalas variables). "
            "**Bias (%)** positivo indica riesgo de sobrestock; negativo indica riesgo de quiebre de inventario."
        )
        st.success(
            f"🏆 **Modelo Recomendado:** **{best_model_name}** "
            f"(WMAPE: **{best_wmape:.2f}%** | Bias: **{best_bias:+.2f}%**)."
        )
    else:
        best_model_name = 'Holt-Winters'
        df_metrics = pd.DataFrame([{
            "Modelo": best_model_name,
            "RMSE": 0.0,
            "MAE": 0.0,
            "MAPE (%)": 0.0,
            "WMAPE (%)": 0.0,
            "Bias (%)": 0.0,
            "Dirección Sesgo": "Sin muestra test"
        }])
        st.info("ℹ️ La serie es muy corta para realizar partición 80/20 de validación; utilizando modelo estándar por defecto.")

    # ==========================================
    # PRONÓSTICO FUTURO CON INTERVALOS BLINDADOS
    # ==========================================
    future_forecast = []
    future_intervals = None

    if 'Prophet' in best_model_name:
        try:
            full_df = ts_data.reset_index().rename(columns={date_col: 'ds', value_col: 'y'})
            m_full = Prophet(
                yearly_seasonality=(freq_option != "Años"),
                weekly_seasonality=(freq_option == "Días"),
                daily_seasonality=False,
                holidays=df_holidays_co if freq_option != "Años" else None
            )
            m_full.fit(full_df)
            future_df = pd.DataFrame({'ds': future_dates})
            p_full = m_full.predict(future_df)
            future_forecast = p_full['yhat'].values
            future_intervals = {
                'lower': p_full['yhat_lower'].values,
                'upper': p_full['yhat_upper'].values
            }
        except BaseException:
            best_model_name = 'Holt-Winters'

    if best_model_name == 'ARIMA':
        try:
            usar_exog_sarimax = not df_exog_completo.empty
            ari_full = SARIMAX(
                ts_data[value_col],
                exog=df_exog_completo if usar_exog_sarimax else None,
                order=(1, 1, 1),
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False)
            forecast_obj = ari_full.get_forecast(
                steps=horizon,
                exog=df_exog_futuro if usar_exog_sarimax else None
            )
            future_forecast = forecast_obj.predicted_mean.values
            ci = forecast_obj.conf_int(alpha=0.05)
            future_intervals = {
                'lower': ci.iloc[:, 0].values,
                'upper': ci.iloc[:, 1].values
            }
        except BaseException:
            best_model_name = 'Holt-Winters'

    if best_model_name == 'Holt-Winters':
        try:
            hw_full = ExponentialSmoothing(ts_data[value_col], trend='add', seasonal=None).fit()
            future_forecast = hw_full.forecast(horizon).values
            residuals = hw_full.fittedvalues - ts_data[value_col]
            std_resid = np.std(residuals) if len(residuals) > 1 else 1.0
            ci_factor = np.minimum(
                1.96 * std_resid * np.sqrt(np.arange(1, horizon + 1)),
                np.abs(future_forecast) * 0.4
            )
            future_intervals = {
                'lower': future_forecast - ci_factor,
                'upper': future_forecast + ci_factor
            }
        except BaseException:
            future_forecast = np.repeat(ts_data[value_col].iloc[-1], horizon)
            std_naive = np.std(ts_data[value_col]) if len(ts_data) > 1 else 1.0
            ci_factor = 1.96 * std_naive * np.sqrt(np.arange(1, horizon + 1))
            future_intervals = {
                'lower': future_forecast - ci_factor,
                'upper': future_forecast + ci_factor
            }
    elif best_model_name == 'Croston':
        future_forecast, lower_c, upper_c = croston_forecast(ts_data[value_col], horizon)
        future_intervals = {
            'lower': lower_c,
            'upper': upper_c
        }
    elif best_model_name == 'Naive':
        future_forecast = np.repeat(ts_data[value_col].iloc[-1], horizon)
        std_naive = np.std(ts_data[value_col]) if len(ts_data) > 1 else 1.0
        ci_factor = 1.96 * std_naive * np.sqrt(np.arange(1, horizon + 1))
        future_intervals = {
            'lower': future_forecast - ci_factor,
            'upper': future_forecast + ci_factor
        }

    # ==========================================
    # 6. GRÁFICA INTERACTIVA DEL PRONÓSTICO (SEPARADORES, VALIDACIÓN 20% Y KPIs EN GRÁFICA)
    # ==========================================
    st.markdown("---")
    st.header(f"📈 Proyección Futura para los Próximos {horizon} {freq_option}")

    # Estadísticas clave del pronóstico futuro
    f_arr_fut = np.asarray(future_forecast, dtype=float)
    f_dates_idx = pd.DatetimeIndex(future_dates)

    prom_pron = float(np.mean(f_arr_fut)) if len(f_arr_fut) > 0 else 0.0
    max_idx_pos = int(np.argmax(f_arr_fut)) if len(f_arr_fut) > 0 else 0
    min_idx_pos = int(np.argmin(f_arr_fut)) if len(f_arr_fut) > 0 else 0

    max_pron = float(f_arr_fut[max_idx_pos]) if len(f_arr_fut) > 0 else 0.0
    min_pron = float(f_arr_fut[min_idx_pos]) if len(f_arr_fut) > 0 else 0.0
    fecha_max_pron = f_dates_idx[max_idx_pos].strftime(date_format_str) if len(f_dates_idx) > 0 else "-"
    fecha_min_pron = f_dates_idx[min_idx_pos].strftime(date_format_str) if len(f_dates_idx) > 0 else "-"

    col_kp1, col_kp2, col_kp3 = st.columns(3)
    col_kp1.metric("Promedio Pronosticado", f"{prom_pron:,.2f}")
    col_kp2.metric("Valor Máximo Pronosticado", f"{max_pron:,.2f}", delta=f"Período: {fecha_max_pron}", delta_color="off")
    col_kp3.metric("Valor Mínimo Pronosticado", f"{min_pron:,.2f}", delta=f"Período: {fecha_min_pron}", delta_color="off")

    fig_future = go.Figure()

    cierre_hist_dt = pd.Timestamp(ts_data.index[-1])

    # 1. Tramo Histórico de Entrenamiento (80%)
    fechas_train_str = [d.strftime('%d/%m/%Y') for d in train.index]
    dias_a_cierre_train = [int((cierre_hist_dt - pd.Timestamp(d)).days) for d in train.index]
    custom_train = np.column_stack([fechas_train_str, dias_a_cierre_train])

    fig_future.add_trace(go.Scatter(
        x=train.index,
        y=train[value_col],
        mode='lines',
        name='Histórico Entrenamiento (80%)',
        line=dict(color='#1d4ed8', width=2.2),
        customdata=custom_train,
        hovertemplate=(
            "<b>Histórico Entrenamiento (80%)</b><br>"
            "Fecha: %{customdata[0]}<br>"
            "Ventas Reales: <b>%{y:,.2f}</b><br>"
            "Días antes del corte pronóstico: %{customdata[1]} días"
            "<extra></extra>"
        )
    ))

    # 2. Tramo Test (20%): Lectura Real vs. Pronóstico del Modelo Ganador
    if len(test) > 0 and best_model_name in val_forecasts:
        test_pred_arr = np.asarray(val_forecasts[best_model_name], dtype=float)
        test_real_arr = test[value_col].values.astype(float)
        inicio_test_dt = pd.Timestamp(test.index[0])

        fechas_test_str = [d.strftime('%d/%m/%Y') for d in test.index]
        diff_ventas_arr = test_pred_arr - test_real_arr
        diff_pct_arr = np.where(
            test_real_arr != 0,
            (diff_ventas_arr / test_real_arr) * 100.0,
            0.0
        )
        dias_desde_inicio_test = [int((pd.Timestamp(d) - inicio_test_dt).days) for d in test.index]
        dias_hasta_corte_fut = [int((cierre_hist_dt - pd.Timestamp(d)).days) for d in test.index]

        custom_test_real = np.column_stack([
            fechas_test_str,
            test_pred_arr,
            diff_ventas_arr,
            diff_pct_arr,
            dias_desde_inicio_test,
            dias_hasta_corte_fut
        ])

        # Empalme visual continuo desde el último punto de Train hacia Test Real
        x_test_real_bridge = [train.index[-1]] + list(test.index)
        y_test_real_bridge = [float(train[value_col].iloc[-1])] + list(test_real_arr)
        custom_test_real_bridge = np.vstack([
            [train.index[-1].strftime('%d/%m/%Y'), float(train[value_col].iloc[-1]), 0.0, 0.0, 0, int((cierre_hist_dt - pd.Timestamp(train.index[-1])).days)],
            custom_test_real
        ])

        fig_future.add_trace(go.Scatter(
            x=x_test_real_bridge,
            y=y_test_real_bridge,
            mode='lines+markers',
            name='Lectura Real Test (20%)',
            line=dict(color='#0f172a', width=2.2),
            marker=dict(size=6, color='#0f172a'),
            customdata=custom_test_real_bridge,
            hovertemplate=(
                "<b>Lectura Real — Muestra Test (20%)</b><br>"
                "Fecha: %{customdata[0]}<br>"
                "Ventas Reales: <b>%{y:,.2f}</b><br>"
                "Estimado Modelo: %{customdata[1]:,.2f}<br>"
                "Dif. Ventas (Est - Real): <b>%{customdata[2]:+,.2f}</b> (%{customdata[3]:+.1f}%)<br>"
                "Dif. Tiempo: +%{customdata[4]} días desde inicio Test (faltan %{customdata[5]} días al corte)"
                "<extra></extra>"
            )
        ))

        custom_test_pred = np.column_stack([
            fechas_test_str,
            test_real_arr,
            diff_ventas_arr,
            diff_pct_arr,
            dias_desde_inicio_test,
            dias_hasta_corte_fut
        ])

        fig_future.add_trace(go.Scatter(
            x=test.index,
            y=test_pred_arr,
            mode='lines+markers',
            name=f'Validación Test 20% ({best_model_name})',
            line=dict(color='#f59e0b', width=2.2, dash='dot'),
            marker=dict(size=7, symbol='diamond', color='#f59e0b'),
            customdata=custom_test_pred,
            hovertemplate=(
                f"<b>Pronóstico Validación 20% ({best_model_name})</b><br>"
                "Fecha: %{customdata[0]}<br>"
                "Ventas Estimadas: <b>%{y:,.2f}</b><br>"
                "Ventas Reales: %{customdata[1]:,.2f}<br>"
                "Dif. Ventas (Est - Real): <b>%{customdata[2]:+,.2f}</b> (%{customdata[3]:+.1f}%)<br>"
                "Dif. Tiempo: +%{customdata[4]} días desde inicio Test (faltan %{customdata[5]} días al corte)"
                "<extra></extra>"
            )
        ))

    # 3. Pronóstico Futuro + Intervalo de Confianza (95%)
    bridge_dates = [ts_data.index[-1]] + list(future_dates)
    bridge_forecast = [float(ts_data[value_col].iloc[-1])] + list(f_arr_fut)

    ultimo_real_val = float(ts_data[value_col].iloc[-1])
    fechas_fut_bridge_str = [d.strftime('%d/%m/%Y') for d in bridge_dates]
    dias_fut_bridge = [int((pd.Timestamp(d) - cierre_hist_dt).days) for d in bridge_dates]
    diff_vs_cierre = [float(v - ultimo_real_val) for v in bridge_forecast]

    if future_intervals is not None:
        bridge_upper = [ultimo_real_val] + list(future_intervals['upper'])
        bridge_lower = [ultimo_real_val] + list(future_intervals['lower'])
    else:
        bridge_upper = bridge_forecast
        bridge_lower = bridge_forecast

    custom_fut_bridge = np.column_stack([
        fechas_fut_bridge_str,
        dias_fut_bridge,
        diff_vs_cierre,
        bridge_lower,
        bridge_upper
    ])

    fig_future.add_trace(go.Scatter(
        x=bridge_dates,
        y=bridge_forecast,
        mode='lines+markers',
        name=f'Pronóstico Futuro ({best_model_name})',
        line=dict(color='#16a34a', width=2.6, dash='dash'),
        marker=dict(size=7, color='#16a34a'),
        customdata=custom_fut_bridge,
        hovertemplate=(
            f"<b>Pronóstico Futuro ({best_model_name})</b><br>"
            "Fecha: %{customdata[0]}<br>"
            "Ventas Proyectadas: <b>%{y:,.2f}</b><br>"
            "Dif. Ventas vs. Último Real: <b>%{customdata[2]:+,.2f}</b><br>"
            "Horizonte: +%{customdata[1]} días desde el corte histórico<br>"
            "IC 95%: [%{customdata[3]:,.2f} — %{customdata[4]:,.2f}]"
            "<extra></extra>"
        )
    ))

    if future_intervals is not None:
        fig_future.add_trace(go.Scatter(
            x=bridge_dates + bridge_dates[::-1],
            y=bridge_upper + bridge_lower[::-1],
            fill='toself',
            fillcolor='rgba(22, 163, 74, 0.16)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Intervalo de Confianza (95%)',
            hoverinfo='skip'
        ))

    # 4. Líneas verticales punteadas de separación
    # Separador 1: Inicio de Validación Test (20%)
    if len(test) > 0:
        x_sep_test = pd.Timestamp(test.index[0]).isoformat()
        fig_future.add_vline(
            x=x_sep_test,
            line_width=1.8,
            line_dash="dot",
            line_color="#d97706"
        )
        fig_future.add_annotation(
            x=x_sep_test,
            y=1.04,
            yref="paper",
            text="Inicio Test (20%)",
            showarrow=False,
            font=dict(size=11, color="#b45309"),
            bgcolor="rgba(254, 243, 199, 0.9)",
            bordercolor="#d97706",
            borderwidth=1
        )

    # Separador 2: Frontera entre Histórico Real y Pronóstico Futuro
    x_sep_fut = cierre_hist_dt.isoformat()
    fig_future.add_vline(
        x=x_sep_fut,
        line_width=2.2,
        line_dash="dash",
        line_color="#dc2626"
    )
    fig_future.add_annotation(
        x=x_sep_fut,
        y=1.04,
        yref="paper",
        text="Corte Histórico | Pronóstico",
        showarrow=False,
        font=dict(size=11, color="#b91c1c"),
        bgcolor="rgba(254, 226, 226, 0.9)",
        bordercolor="#dc2626",
        borderwidth=1
    )

    # 5. Caja resumen dentro de la gráfica con Promedio, Máximo y Mínimo del Pronóstico
    resumen_box_txt = (
        f"<b>📊 Resumen Pronóstico ({horizon} {freq_option})</b><br>"
        f"• Promedio: <b>{prom_pron:,.2f}</b><br>"
        f"• Máximo: <b>{max_pron:,.2f}</b> ({fecha_max_pron})<br>"
        f"• Mínimo: <b>{min_pron:,.2f}</b> ({fecha_min_pron})"
    )
    fig_future.add_annotation(
        xref="paper",
        yref="paper",
        x=0.015,
        y=0.97,
        xanchor="left",
        yanchor="top",
        align="left",
        text=resumen_box_txt,
        showarrow=False,
        font=dict(size=12, color="#0f172a"),
        bgcolor="rgba(255, 255, 255, 0.92)",
        bordercolor="#16a34a",
        borderwidth=1.5,
        borderpad=8
    )

    fig_future.update_layout(
        title=dict(
            text=f"Evaluación (Train 80% / Test 20%) y Proyección a {horizon} {freq_option} — Modelo {best_model_name}",
            y=0.96
        ),
        xaxis_title=f"Fecha ({freq_option})",
        yaxis_title="Valor / Ventas",
        hovermode="closest",
        hoverlabel=dict(
            bgcolor="white",
            font_size=12,
            font_color="#0f172a",
            bordercolor="#94a3b8"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.28,
            xanchor="center",
            x=0.5
        ),
        margin=dict(t=85, b=95),
        height=540,
        template="plotly_white"
    )
    st.plotly_chart(fig_future, use_container_width=True)
    
    # ==========================================
    # 7. DESCARGA DEL REPORTE EXCEL (CON SUPUESTOS DEL ESCENARIO)
    # ==========================================
    st.markdown("---")
    st.header("📥 Descargar Reporte en Excel")

    df_export_future = pd.DataFrame({
        f'Fecha_Proyectada ({freq_option})': future_dates.strftime(date_format_str),
        'Pronostico': future_forecast
    })

    if future_intervals is not None:
        df_export_future['Limite_Inferior'] = future_intervals['lower']
        df_export_future['Limite_Superior'] = future_intervals['upper']

    eventos_activos_txt = (
        ", ".join([f"{ev['holiday']} ({ev['ds'].strftime('%d/%m/%Y')})" for ev in df_moviles])
        if len(df_moviles) > 0
        else "Ninguno personalizado (Solo festivos oficiales de Colombia)"
    )

    exog_seleccionadas_txt = (
        ", ".join(selected_exog_cols)
        if selected_exog_cols
        else "Ninguna adicional"
    )

    adf_resumen_txt = (
        f"Estacionaria (p = {adf_pvalue:.4f}, estadístico = {adf_stat:.4f})"
        if es_estacionaria and adf_pvalue is not None
        else (f"No Estacionaria (p = {adf_pvalue:.4f}, estadístico = {adf_stat:.4f})" if adf_pvalue is not None else "No evaluado")
    )

    df_supuestos = pd.DataFrame([
        {"Parámetro del Escenario": "Archivo Fuente", "Valor / Configuración": uploaded_file.name},
        {"Parámetro del Escenario": "Variable Objetivo", "Valor / Configuración": value_col},
        {"Parámetro del Escenario": "Variables Exógenas Seleccionadas", "Valor / Configuración": exog_seleccionadas_txt},
        {"Parámetro del Escenario": "Incluir Festivos/Eventos en SARIMAX", "Valor / Configuración": "Sí" if incluir_festivos_exog else "No"},
        {"Parámetro del Escenario": "Rango Histórico Analizado", "Valor / Configuración": f"{start_date.strftime('%d/%m/%Y')} a {end_date.strftime('%d/%m/%Y')}"},
        {"Parámetro del Escenario": "Frecuencia de Agregación", "Valor / Configuración": f"{freq_option} ({freq_code})"},
        {"Parámetro del Escenario": "Método de Agregación", "Valor / Configuración": agg_option},
        {"Parámetro del Escenario": "Total Períodos Históricos", "Valor / Configuración": len(ts_data)},
        {"Parámetro del Escenario": "Horizonte Proyectado", "Valor / Configuración": f"{horizon} {freq_option}"},
        {"Parámetro del Escenario": "Tratamiento de Anomalías", "Valor / Configuración": tratamiento_opcion},
        {"Parámetro del Escenario": "Anomalías Detectadas", "Valor / Configuración": int(mask_anom.sum())},
        {"Parámetro del Escenario": "Detalle Tratamiento Anomalías", "Valor / Configuración": tratamiento_msg},
        {"Parámetro del Escenario": "Test Estacionariedad (ADF)", "Valor / Configuración": adf_resumen_txt},
        {"Parámetro del Escenario": "Estructura Estacional Sugerida", "Valor / Configuración": notacion_sarima},
        {"Parámetro del Escenario": "Fuerza Estacional Observada", "Valor / Configuración": fuerza_estacional_txt},
        {"Parámetro del Escenario": "Eventos Móviles Activos", "Valor / Configuración": eventos_activos_txt},
        {"Parámetro del Escenario": "Modelo Ganador (Menor RMSE)", "Valor / Configuración": best_model_name},
        {"Parámetro del Escenario": "Demanda Total Proyectada", "Valor / Configuración": round(float(np.sum(future_forecast)), 2)},
        {"Parámetro del Escenario": "Demanda Promedio Proyectada", "Valor / Configuración": round(float(np.mean(future_forecast)), 2)},
    ])

    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df_supuestos.to_excel(writer, sheet_name='Supuestos_Escenario', index=False)
        df_metrics.to_excel(writer, sheet_name='Metricas_Evaluacion', index=False)
        if not df_impacto.empty:
            df_impacto.to_excel(writer, sheet_name='Impacto_Exogenas', index=False)
        df_export_future.to_excel(writer, sheet_name=f'Pronostico_{horizon}_Eventos', index=False)
        df_holidays_co.to_excel(writer, sheet_name='Eventos_Y_Festivos', index=False)

    st.download_button(
        label=f"↓ Descargar Pronóstico ({horizon} {freq_option}) en Excel",
        data=output.getvalue(),
        file_name=f"Pronostico_{horizon}_{freq_option}_{best_model_name}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

else:
    st.info("👋 Por favor sube un archivo CSV o Excel en la barra lateral para comenzar.")
