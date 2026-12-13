# Del dato sintético a la evaluación

1. `samples` crea 90 ejemplos, 30 de cada clase, variando tres medidas alrededor de centros prefijados. La semilla hace reproducible el ejemplo en un mismo entorno.
2. `stratified_split` reserva 8 ejemplos de cada grupo para evaluación. Los 66 restantes son de entrenamiento; ninguna fila se usa en los dos grupos.
3. `fit_scaler` calcula media y desviación solo con entrenamiento. `transform` aplica esos parámetros a ambos grupos. Esto evita que se filtre información de prueba al preprocesamiento. Una característica constante usa divisor 1.
4. Cada predicción calcula distancias euclidianas y elige la clase más frecuente entre los vecinos. El voto se desempata alfabéticamente. La referencia siempre predice la clase mayoritaria observada en entrenamiento.
5. En la matriz de confusión, cada fila es la etiqueta real y cada columna la predicción. El recall mide qué proporción de ejemplos de una clase fueron identificados.

## Ejercicio

Crea una separación estratificada dentro de las 66 filas de entrenamiento. Ajusta el escalador solo con la parte de entrenamiento interna, compara tres valores de k con la parte de validación y elige uno. Después ajusta otra vez con las 66 filas y mide una sola vez en las 24 originales. Compara los errores por clase y explica por qué no conviene elegir k directamente con la prueba final.

## Límites

Las clases y medidas se inventaron y las clases tienen el mismo tamaño. Una buena métrica aquí no valida una clasificación botánica ni el rendimiento con clases raras o medidas nuevas. Calcular y ordenar todas las distancias por consulta es costoso con más datos.
