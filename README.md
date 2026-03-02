# 25-26_3_R9_Verde_Claro

### Objetivo del reto:
El reto busca valorar una opción financiera asiática sobre tres acciones del Dow Jones, simulando la evolución de los precios con métodos matemáticos 
y comparando los resultados con un modelo de machine learning, integrando finanzas y análisis de datos en un proyecto práctico.

1. **Simulación Monte Carlo**: para estimar el valor de la opción a partir del comportamiento simulado de los activos subyacentes.  
2. **Red neuronal artificial**: para predecir el valor presente de la opción reduciendo la carga computacional y mejorando la precisión.
   
---

## Estructura del repositorio

*Datos/*
Contiene los datasets originales y transformados utilizados a lo largo del proyecto.
Incluye precios históricos de las acciones seleccionadas y versiones preprocesadas listas para análisis y modelado.

*Preprocesamiento.ipynb*
Notebook inicial donde se:
- Limpian y transforman los datos.
- Calculan rendimientos logarítmicos.
- Preparan las series temporales para su uso en las simulaciones y modelos.

*SeleccionDeCartera.ipynb*
Define y construye la cartera de activos subyacentes, seleccionando las tres acciones del Dow Jones que formarán parte del análisis.
Incluye métricas estadísticas, correlaciones y la ponderación de cada activo en la cartera.

*Simulacion_montecarlo_Verde_Claro.ipynb*
Implementa la Simulación Monte Carlo desarrollada por el equipo, diferente de la versión base proporcionada por los profesores.
Permite estimar el valor esperado de la opción asiática mediante la simulación de trayectorias de precios bajo distintos supuestos de volatilidad y correlación.

*Red_Neuronal.ipynb*
Construye y entrena una red neuronal artificial para aproximar el valor de la opción utilizando las variables generadas por Monte Carlo como conjunto de entrenamiento.
El modelo busca optimizar el tiempo de cómputo manteniendo una alta precisión.

*Analisis_Series_Temporales.ipynb*
Realiza un análisis adicional de las series temporales de precios y rendimientos.
Incluye visualizaciones, descomposición de tendencias y volatilidad, y comparación entre simulaciones y datos reales.

*funciones.py*
Archivo con funciones auxiliares reutilizables utilizadas en varios notebooks, como:
- Cálculo de métricas estadísticas.
- Simulación de trayectorias.
- Evaluación de resultados.

*VerdeClaroR9.yml*
Archivo de entorno con las dependencias necesarias (Python, NumPy, Pandas, TensorFlow, etc.) para ejecutar los notebooks de forma reproducible.

<b>Orden de ejecución recomendado<b>
1. Preprocesamiento.ipynb
2. SeleccionDeCartera.ipynb
3. Analisis_Series_Temporales.ipynb
4. Red_Neuronal.ipynb
