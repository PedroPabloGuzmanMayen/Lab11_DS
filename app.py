import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import gradio as gr
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from datetime import datetime, timedelta

def convertir_fecha(fecha):
    """Convierte cualquier formato de fecha a datetime de pandas sin timezone"""
    if isinstance(fecha, (int, float)):
        return pd.to_datetime(fecha, unit='s').tz_localize(None) if pd.notna(fecha) else None
    elif isinstance(fecha, str):
        dt = pd.to_datetime(fecha)
        return dt.tz_localize(None) if dt.tzinfo is not None else dt
    elif hasattr(fecha, 'tz_localize') and fecha.tzinfo is not None:
        return fecha.tz_localize(None)
    return fecha


i2024 = pd.read_excel("./data/Importaciones_combustibles_2024.xlsx", skiprows=6, nrows=288)
i2025 = pd.read_excel("./data/Importaciones_combustibles_2025.xlsx", skiprows=6, nrows=5)

for df in (i2024, i2025):
    df.columns = df.columns.str.strip().str.lower()

importaciones = pd.concat([i2024, i2025], ignore_index=True)


importaciones.loc[:203, 'diesel bajo azufre'] = importaciones.loc[:203, 'diesel alto azufre']
importaciones['diesel'] = importaciones['diesel bajo azufre']

importaciones["fecha"] = pd.to_datetime(importaciones["fecha"], errors='coerce')
importaciones = importaciones.dropna(subset=['fecha'])


importaciones['año'] = importaciones['fecha'].dt.year
importaciones['mes'] = importaciones['fecha'].dt.month
importaciones['trimestre'] = importaciones['fecha'].dt.quarter

print(f"Rango de fechas: {importaciones['fecha'].min()} a {importaciones['fecha'].max()}")
print(f"Total de registros: {len(importaciones)}")


def preparar_datos_prediccion(df_original, combustible):
    """Prepara los datos para entrenamiento de modelos ML"""
    df = df_original.copy()
    

    df['año_feat'] = df['fecha'].dt.year
    df['mes_feat'] = df['fecha'].dt.month
    df['dia'] = df['fecha'].dt.day
    df['trimestre_feat'] = df['fecha'].dt.quarter
    df['dia_año'] = df['fecha'].dt.dayofyear
    

    df['tendencia'] = range(len(df))
    

    if len(df) >= 3:
        df['ma_3'] = df[combustible].rolling(window=3, min_periods=1).mean()
    else:
        df['ma_3'] = df[combustible]
    
    if len(df) >= 6:
        df['ma_6'] = df[combustible].rolling(window=6, min_periods=1).mean()
    else:
        df['ma_6'] = df[combustible]
    
    # Lags
    df['lag_1'] = df[combustible].shift(1).fillna(df[combustible].iloc[0])
    df['lag_2'] = df[combustible].shift(2).fillna(df[combustible].iloc[0])
    
    return df

def entrenar_modelos(df, combustible, test_size=0.2):
    """Entrena 3 modelos de ML y retorna métricas"""
    
    df_prep = preparar_datos_prediccion(df, combustible)
    
    feature_cols = ['año_feat', 'mes_feat', 'trimestre_feat', 'dia_año', 'tendencia', 
                    'ma_3', 'ma_6', 'lag_1', 'lag_2']
    
    X = df_prep[feature_cols].values
    y = df_prep[combustible].values
    

    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    

    modelos = {
        'Regresión Lineal': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5)
    }
    
    resultados = {}
    
    for nombre, modelo in modelos.items():
        if nombre == 'Regresión Lineal':
            modelo.fit(X_train_scaled, y_train)
            y_pred = modelo.predict(X_test_scaled)
        else:
            modelo.fit(X_train, y_train)
            y_pred = modelo.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        resultados[nombre] = {
            'modelo': modelo,
            'scaler': scaler if nombre == 'Regresión Lineal' else None,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'y_pred': y_pred,
            'y_test': y_test
        }
    
    return resultados, feature_cols, df_prep

def viz_serie_temporal(inicio, fin, combustible):
    try:
        inicio = convertir_fecha(inicio)
        fin = convertir_fecha(fin)
        
        dff = importaciones[(importaciones["fecha"] >= inicio) & (importaciones["fecha"] <= fin)].copy()
        
        if len(dff) == 0:
            fig = go.Figure()
            fig.add_annotation(text="No hay datos en el rango", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
            return fig
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=dff["fecha"], y=dff[combustible], mode='lines+markers', name=combustible.title()))
        fig.update_layout(title=f"📈 Serie Temporal: {combustible.title()}", xaxis_title="Fecha", 
                         yaxis_title="Valor (Q)", height=500, template='plotly_white')
        return fig
    except Exception as e:
        print(f"Error: {e}")
        fig = go.Figure()
        fig.add_annotation(text=f"Error: {e}", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

def viz_comparacion_multiple(inicio, fin):
    try:
        inicio = convertir_fecha(inicio)
        fin = convertir_fecha(fin)
        dff = importaciones[(importaciones["fecha"] >= inicio) & (importaciones["fecha"] <= fin)].copy()
        
        if len(dff) == 0:
            fig = go.Figure()
            fig.add_annotation(text="No hay datos", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
            return fig
        
        fig = go.Figure()
        colores = ['#1f77b4', '#ff7f0e', '#2ca02c']
        for i, comb in enumerate(["gasolina regular", "gasolina superior", "diesel"]):
            if comb in dff.columns:
                fig.add_trace(go.Scatter(x=dff["fecha"], y=dff[comb], mode='lines', 
                                        name=comb.title(), line=dict(color=colores[i], width=2)))
        
        fig.update_layout(title="🔄 Comparación de Combustibles", xaxis_title="Fecha", 
                         yaxis_title="Valor (Q)", height=500, template='plotly_white')
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error: {e}", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

def viz_distribucion_anual(combustible):
    fig = go.Figure()
    for año in sorted(importaciones['año'].unique()):
        datos_año = importaciones[importaciones['año'] == año][combustible]
        fig.add_trace(go.Box(y=datos_año, name=str(año), boxmean='sd'))
    fig.update_layout(title=f"📊 Distribución Anual: {combustible.title()}", 
                     yaxis_title="Valor (Q)", height=500, template='plotly_white')
    return fig

def viz_heatmap_mensual(combustible):
    pivot = importaciones.pivot_table(values=combustible, index='mes', columns='año', aggfunc='mean')
    fig = go.Figure(data=go.Heatmap(z=pivot.values, x=pivot.columns, 
                                     y=['Ene','Feb','Mar','Abr','May','Jun','Jul','Ago','Sep','Oct','Nov','Dic'],
                                     colorscale='Viridis'))
    fig.update_layout(title=f"🌡️ Heatmap Mensual: {combustible.title()}", height=500, template='plotly_white')
    return fig

def viz_tendencia_trimestral(combustible):
    trimestral = importaciones.groupby(['año', 'trimestre'])[combustible].mean().reset_index()
    trimestral['periodo'] = trimestral['año'].astype(str) + '-Q' + trimestral['trimestre'].astype(str)
    fig = px.bar(trimestral, x='periodo', y=combustible, color=combustible, color_continuous_scale='Blues',
                title=f"📅 Tendencia Trimestral: {combustible.title()}")
    fig.update_layout(height=500, template='plotly_white')
    return fig

def viz_crecimiento_interanual(combustible):
    anual = importaciones.groupby('año')[combustible].mean().reset_index()
    anual['crecimiento_%'] = anual[combustible].pct_change() * 100
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=anual['año'], y=anual[combustible], name="Valor Promedio"), secondary_y=False)
    fig.add_trace(go.Scatter(x=anual['año'], y=anual['crecimiento_%'], name="Crecimiento %", 
                            mode='lines+markers', line=dict(color='red', width=3)), secondary_y=True)
    fig.update_layout(title=f"📈 Crecimiento Interanual: {combustible.title()}", height=500, template='plotly_white')
    return fig

def viz_area_apilada(inicio, fin):
    try:
        inicio = convertir_fecha(inicio)
        fin = convertir_fecha(fin)
        dff = importaciones[(importaciones["fecha"] >= inicio) & (importaciones["fecha"] <= fin)].copy()
        
        fig = go.Figure()
        for comb in ["gasolina regular", "gasolina superior", "diesel"]:
            if comb in dff.columns:
                fig.add_trace(go.Scatter(x=dff["fecha"], y=dff[comb], mode='lines', 
                                        name=comb.title(), stackgroup='one'))
        
        fig.update_layout(title="🏔️ Área Apilada", height=500, template='plotly_white')
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error: {e}", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

def viz_violin_comparativo():
    fig = go.Figure()
    for comb in ["gasolina regular", "gasolina superior", "diesel"]:
        fig.add_trace(go.Violin(y=importaciones[comb], name=comb.title(), box_visible=True, meanline_visible=True))
    fig.update_layout(title="🎻 Violin Plot", height=500, template='plotly_white')
    return fig

def viz_estadisticas(inicio, fin, combustible):
    try:
        inicio = convertir_fecha(inicio)
        fin = convertir_fecha(fin)
        dff = importaciones[(importaciones["fecha"] >= inicio) & (importaciones["fecha"] <= fin)].copy()
        
        if len(dff) == 0:
            return pd.DataFrame({'Métrica': ['Error'], 'Valor': ['No hay datos']})
        
        stats = dff[combustible].describe().to_frame().reset_index()
        stats.columns = ["Métrica", "Valor"]
        stats['Valor'] = stats['Valor'].round(2)
        
        varianza = dff[combustible].var()
        media = dff[combustible].mean()
        adicionales = pd.DataFrame({
            'Métrica': ['Varianza', 'Coef. Variación (%)', 'Rango'],
            'Valor': [round(varianza, 2), round((dff[combustible].std() / media * 100), 2), 
                     round(dff[combustible].max() - dff[combustible].min(), 2)]
        })
        
        return pd.concat([stats, adicionales], ignore_index=True)
    except Exception as e:
        return pd.DataFrame({'Métrica': ['Error'], 'Valor': [str(e)]})

def viz_prediccion(fecha_inicio_pred, fecha_fin_pred, combustible):
    try:
        fecha_inicio_pred = convertir_fecha(fecha_inicio_pred)
        fecha_fin_pred = convertir_fecha(fecha_fin_pred)
        
        resultados, feature_cols, df_prep = entrenar_modelos(importaciones, combustible)
        
        fechas_futuras = pd.date_range(start=fecha_inicio_pred, end=fecha_fin_pred, freq='MS')
        
        df_futuro = pd.DataFrame({'fecha': fechas_futuras})
        df_futuro['año_feat'] = df_futuro['fecha'].dt.year
        df_futuro['mes_feat'] = df_futuro['fecha'].dt.month
        df_futuro['dia'] = df_futuro['fecha'].dt.day
        df_futuro['trimestre_feat'] = df_futuro['fecha'].dt.quarter
        df_futuro['dia_año'] = df_futuro['fecha'].dt.dayofyear
        df_futuro['tendencia'] = range(len(df_prep), len(df_prep) + len(df_futuro))
        
        ultimo_valor = df_prep[combustible].iloc[-1]
        df_futuro['ma_3'] = ultimo_valor
        df_futuro['ma_6'] = ultimo_valor
        df_futuro['lag_1'] = ultimo_valor
        df_futuro['lag_2'] = ultimo_valor
        
        X_futuro = df_futuro[feature_cols].values
        
        fig = go.Figure()
        
        # Históricos
        fig.add_trace(go.Scatter(x=importaciones['fecha'], y=importaciones[combustible],
                                mode='lines', name='Datos Históricos', line=dict(color='#1f77b4', width=2)))
        
        colores = ['#ff7f0e', '#2ca02c', '#d62728']
        
        for i, (nombre, resultado) in enumerate(resultados.items()):
            modelo = resultado['modelo']
            scaler = resultado['scaler']
            
            if nombre == 'Regresión Lineal':
                predicciones = modelo.predict(scaler.transform(X_futuro))
            else:
                predicciones = modelo.predict(X_futuro)
            
            fig.add_trace(go.Scatter(x=fechas_futuras, y=predicciones, mode='lines+markers',
                                    name=f'{nombre} (R²: {resultado["r2"]:.3f})',
                                    line=dict(color=colores[i], width=2, dash='dash'), marker=dict(size=8)))
        
        fig.update_layout(title=f"🔮 Predicción: {combustible.title()}", xaxis_title="Fecha",
                         yaxis_title="Valor (Q)", height=600, template='plotly_white', hovermode='x unified')
        
        return fig
    
    except Exception as e:
        print(f"Error en predicción: {e}")
        import traceback
        traceback.print_exc()
        fig = go.Figure()
        fig.add_annotation(text=f"Error: {str(e)}", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

def viz_comparacion_modelos(combustible):
    try:
        resultados, _, _ = entrenar_modelos(importaciones, combustible)
        
        fig = make_subplots(rows=2, cols=2,
                           subplot_titles=('MAE', 'RMSE', 'R² Score', 'Predicciones vs Real'),
                           specs=[[{"type": "bar"}, {"type": "bar"}],
                                 [{"type": "bar"}, {"type": "scatter"}]])
        
        nombres = list(resultados.keys())
        maes = [resultados[n]['mae'] for n in nombres]
        rmses = [resultados[n]['rmse'] for n in nombres]
        r2s = [resultados[n]['r2'] for n in nombres]
        
        colores = ['#ff7f0e', '#2ca02c', '#d62728']
        
        fig.add_trace(go.Bar(x=nombres, y=maes, marker_color=colores, showlegend=False), row=1, col=1)
        fig.add_trace(go.Bar(x=nombres, y=rmses, marker_color=colores, showlegend=False), row=1, col=2)
        fig.add_trace(go.Bar(x=nombres, y=r2s, marker_color=colores, showlegend=False), row=2, col=1)
        
        for i, nombre in enumerate(nombres):
            y_test = resultados[nombre]['y_test']
            y_pred = resultados[nombre]['y_pred']
            fig.add_trace(go.Scatter(x=y_test, y=y_pred, mode='markers', name=nombre,
                                    marker=dict(color=colores[i], size=8)), row=2, col=2)
        
        min_val = min([resultados[n]['y_test'].min() for n in nombres])
        max_val = max([resultados[n]['y_test'].max() for n in nombres])
        fig.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val], mode='lines',
                                name='Perfecto', line=dict(color='black', dash='dash')), row=2, col=2)
        
        fig.update_xaxes(title_text="Valor Real", row=2, col=2)
        fig.update_yaxes(title_text="Valor Predicho", row=2, col=2)
        
        fig.update_layout(title=f"📊 Comparación Modelos: {combustible.title()}", height=800, template='plotly_white')
        
        return fig
    
    except Exception as e:
        print(f"Error: {e}")
        fig = go.Figure()
        fig.add_annotation(text=f"Error: {str(e)}", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig

def viz_metricas_modelos(combustible):
    try:
        resultados, _, _ = entrenar_modelos(importaciones, combustible)
        
        metricas = []
        for nombre, resultado in resultados.items():
            metricas.append({
                'Modelo': nombre,
                'MAE': round(resultado['mae'], 2),
                'RMSE': round(resultado['rmse'], 2),
                'R² Score': round(resultado['r2'], 4),
                'Error Promedio (%)': round((resultado['mae'] / resultado['y_test'].mean()) * 100, 2)
            })
        
        df_metricas = pd.DataFrame(metricas)
        return df_metricas.sort_values('R² Score', ascending=False)
    
    except Exception as e:
        return pd.DataFrame({'Error': [str(e)]})

# ============================
# UI GRADIO
# ============================
with gr.Blocks(title="Dashboard Combustibles Guatemala", theme=gr.themes.Soft()) as app:

    gr.Markdown("# ⛽ Dashboard de Combustibles en Guatemala (2001-2025)")
    
    with gr.Accordion("🔍 Info del Dataset", open=False):
        gr.Markdown(f"""
        **Rango:** {importaciones['fecha'].min().date()} a {importaciones['fecha'].max().date()}  
        **Registros:** {len(importaciones)}
        """)

    with gr.Row():
        inicio = gr.DateTime(label="📅 Fecha inicio", value="2001-01-01 00:00:00")
        fin = gr.DateTime(label="📅 Fecha fin", value="2025-12-31 23:59:59")
        combustible = gr.Dropdown(["gasolina regular", "gasolina superior", "diesel"],
                                 value="diesel", label="⛽ Combustible")

    with gr.Tabs():
        with gr.Tab("📈 Serie Temporal"):
            grafico1 = gr.Plot()
            gr.Button("🔄 Actualizar").click(viz_serie_temporal, [inicio, fin, combustible], grafico1)
            app.load(viz_serie_temporal, [inicio, fin, combustible], grafico1)
        
        with gr.Tab("🔄 Comparación"):
            grafico2 = gr.Plot()
            gr.Button("🔄 Actualizar").click(viz_comparacion_multiple, [inicio, fin], grafico2)
        
        with gr.Tab("📊 Distribución"):
            grafico3 = gr.Plot()
            gr.Button("🔄 Actualizar").click(viz_distribucion_anual, [combustible], grafico3)
        
        with gr.Tab("🌡️ Heatmap"):
            grafico4 = gr.Plot()
            gr.Button("🔄 Actualizar").click(viz_heatmap_mensual, [combustible], grafico4)
        
        with gr.Tab("📅 Trimestral"):
            grafico5 = gr.Plot()
            gr.Button("🔄 Actualizar").click(viz_tendencia_trimestral, [combustible], grafico5)
        
        with gr.Tab("📈 Crecimiento"):
            grafico6 = gr.Plot()
            gr.Button("🔄 Actualizar").click(viz_crecimiento_interanual, [combustible], grafico6)
        
        with gr.Tab("🏔️ Área"):
            grafico7 = gr.Plot()
            gr.Button("🔄 Actualizar").click(viz_area_apilada, [inicio, fin], grafico7)
        
        with gr.Tab("🎻 Violin"):
            grafico8 = gr.Plot()
            gr.Button("🔄 Actualizar").click(viz_violin_comparativo, outputs=grafico8)
        
        with gr.Tab("📊 Estadísticas"):
            tabla_stats = gr.DataFrame()
            gr.Button("📊 Calcular").click(viz_estadisticas, [inicio, fin, combustible], tabla_stats)
        
        with gr.Tab("🔮 Predicción ML"):
            gr.Markdown("### Predicción con 3 Modelos de Machine Learning")
            with gr.Row():
                fecha_inicio_pred = gr.DateTime(label="Inicio", value="2025-06-01 00:00:00")
                fecha_fin_pred = gr.DateTime(label="Fin", value="2026-12-31 23:59:59")
            
            grafico_pred = gr.Plot()
            gr.Button("🔮 Predecir", variant="primary", size="lg").click(
                viz_prediccion, [fecha_inicio_pred, fecha_fin_pred, combustible], grafico_pred)
        
        with gr.Tab("📊 Evaluación ML"):
            gr.Markdown("### Comparación de Rendimiento de Modelos")
            grafico_comp = gr.Plot()
            tabla_metricas = gr.DataFrame()
            
            btn_eval = gr.Button("📊 Evaluar Modelos", variant="primary", size="lg")
            btn_eval.click(viz_comparacion_modelos, [combustible], grafico_comp)
            btn_eval.click(viz_metricas_modelos, [combustible], tabla_metricas)

    gr.Markdown("""
    ---
    ### Modelos de ML:
    - **Regresión Lineal**: simple y certero
    - **Random Forest**: 100 árboles de decisión
    - **Gradient Boosting**: Modelo de ensamble avanzado
    
    ### 📈 Métricas:
    - **MAE**: Error promedio 
    - **RMSE**: Penaliza errores grandes 
    - **R²**: Explicación de varianza 0-1 
    """)


app.launch(share=True)