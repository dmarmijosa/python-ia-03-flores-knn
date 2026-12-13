# Flores sintéticas con k-NN

Proyecto 03 del portafolio Python e IA. Clasifica tres tipos ficticios de flores a partir de medidas simuladas y compara el modelo con una predicción de clase mayoritaria. No descarga datos ni utiliza bibliotecas externas.

## Ejecutar

Requiere Python 3.11 o posterior.

```sh
python3 flores_knn.py --semilla 17 --k 5
python3 -m unittest -v
```

La salida JSON incluye exactitud, recall por clase y matrices de confusión sobre las mismas 24 filas de prueba. Con esta semilla, k-NN acertó 24 de 24 y la referencia 8 de 24. No extrapoles esos números a flores reales. Consulta [el tutorial](docs/tutorial.md) para seguir el experimento y practicar sin mirar el conjunto de prueba.
