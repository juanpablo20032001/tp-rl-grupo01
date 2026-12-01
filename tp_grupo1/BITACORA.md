# Bitácora del Grupo 01

TP de Aprendizaje por Refuerzo (DiploDatos 2026): Decision Transformer e IQL sobre Goodreads. Los resultados están en [`TP_RL_ID_Grupo_01_local.ipynb`](TP_RL_ID_Grupo_01_local.ipynb) y el código en [`2026/tp/grupo01/`](../2026/tp/grupo01/). Las secciones entre paréntesis (4.3, 7.1, …) remiten al notebook.

## 1. Integrantes y contribuciones

| Integrante | Contribución |
|---|---|
| **[COMPLETAR: nombre]** | Secciones 0 a 2 en Colab: preparación, carga y exploración de Goodreads (distribuciones, tamaños de historial, similitud entre grupos), primera evaluación de las líneas base y armado de episodios. Eligió el dataset. |
| **Juan Pablo Fernández** | Entorno local con GPU. Revisión y corrección de las secciones 0 a 2, sobre una copia del notebook original, y formulación del MDP. Implementación, entrenamiento y evaluación de DT e IQL, return conditioning, calidad de los logs, secciones 9 y 10, reporte y repositorio. Trabajó con Claude Code (ver «Uso de IA»). |
| **[COMPLETAR: otros integrantes, si los hay]** | [COMPLETAR] |

## 2. Etapas

| Etapa | Commit |
|---|---|
| Secciones 0 a 2 en Colab (notebook original, que no forma parte de la entrega). | — |
| Entorno local (Python 3.12, PyTorch con CUDA). Tests del protocolo y líneas base. Corrección de las secciones 0 a 2. | — |
| Código de DT e IQL con sus tests. Experimentos (≈ 1,5 h en GPU) y secciones 3 a 8. | — |
| Secciones 9 y 10; primera versión en el repositorio. | `7311fb4` |
| Corrección de una celda del notebook (punto 4 de «Errores detectados») y reorganización en `tp_grupo1/`. | `76a8534`, `86bcc6c` |
| Reporte; revisión contra la consigna, la guía y la rúbrica; correcciones de redacción. | `6dba451` |

## 3. Decisiones verificadas

| Decisión | Por qué | Evidencia |
|---|---|---|
| Separar train y validación por usuario (`split_by_user`, semilla 0). Elegir todo en validación y usar test sólo para las tablas finales. | Que ningún dato de validación o test influya en el entrenamiento ni en la selección. | `seleccion.json` guarda el criterio y los valores de validación; tabla de la sección 8 del notebook. |
| Evaluador por lotes (`evaluate_batched`) que usa las funciones del protocolo. | `evaluate` corre una sesión por vez: ≈ 340.000 pasadas por la red por modelo en test. | Tests en las cuatro condiciones. Con los modelos entrenados, 1.200 de 1.200 sesiones idénticas a `evaluate` (sección 7.1). |
| DT: las logits de aₜ salen del token sₜ, que lleva rₜ₋₁ y no rₜ. | Que el modelo no vea lo que predice. | `test_dt_prediction_at_t_ignores_current_and_future_tokens` y test de no fuga sobre los modelos entrenados (4.3). |
| DT: segundo rasgo del retorno, R̂ₜ / (20 − t), e inicialización con desvío 0,02. | En la primera prueba corta el DT no aprendía: normalizado ≈ 0 en validación. Con la inicialización por defecto, N(0, 1), la pérdida inicial era 12,3, el doble de la uniforme. | Con los dos cambios, ≈ 0,25 en validación a las 6 épocas. Se hicieron juntos, así que no se aisló el aporte de cada uno. |
| DT: atención estándar y algoritmos deterministas. | PyTorch avisó que la atención «memory efficient» de CUDA no es determinista. | Semillas y versiones en cada `config.json`. |
| DT: retorno pedido 99 (logs random) y 109 (`mixto`). | Mayor normalizado medio en validación. | Barrido de percentiles con 3 semillas (4.4). |
| IQL: un codificador GRU por red y las tres pérdidas en un solo `backward`. | Cada pérdida entrena sólo su red. | `test_iql_each_loss_reaches_only_its_network`. |
| IQL: el último paso es terminal. | No usar V(s′) fuera del episodio. | `test_iql_last_step_is_terminal`. |
| IQL: γ = 0, τ = 0,7, β = 10. | Mayor normalizado medio de π en validación, entre 8 combinaciones. | `seleccion.json`. Barrido con una sola semilla (ver «Qué no se comprobó»). |
| 3 semillas de entrenamiento × 3 de sesión. El desvío entre semillas y el IC por usuario se reportan por separado. | Miden fuentes de variabilidad distintas. | Sección 7. |

## 4. Errores detectados y corregidos

1. **Líneas base del notebook original.** Se leía `return` (suma de ratings) como el retorno normalizado: `random` aparecía con 71 % cuando su normalizado es 0. Se reescribió con `normalized`, y ahora las cifras coinciden con la tabla del protocolo.
2. **Conclusiones de la exploración.** Hablaban de alargar la sesión y evitar el abandono, pero las sesiones siempre tienen 20 pasos. También de un agente que explora, pero el TP es offline. Se corrigieron, y la celda lo indica.
3. **El DT no aprendía** en la primera prueba corta. Se corrigieron la inicialización y la entrada del retorno (ver tabla anterior).
4. **Texto cruzado en el notebook.** Un script de la IA que reemplaza textos puso la interpretación de las curvas de IQL en la celda de las curvas del DT. Se detectó al armar la guía de estudio, y el texto se restauró después de contrastar los números con `curves.csv` (`76a8534`).
5. **Afirmaciones más fuertes que la evidencia.** Se encontraron al revisar contra la consigna y la guía, y se corrigieron en el notebook (`6dba451`) y en el reporte:
   - «π supera al máximo de Q en todas las condiciones»: con grupo oculto empatan (0,426 contra 0,425).
   - «el DT queda al nivel de `item_mean`»: con grupo oculto queda por debajo (−0,012, más que su desvío de 0,009).
   - «con logs `mixto` el DT mejora»: sólo con grupo visible.
   - También se agregó la definición de cold-start estricto.

## 5. Uso de IA

**Herramientas.**
- Gemini: texto de la exploración (sección 1). Después se corrigió, como indica el notebook.
- Claude Code (Anthropic), sobre todo con Claude Opus 5.5: el resto del trabajo.

**Qué hizo la IA.** Juan Pablo Fernández usó Claude Code para:
- preparar el entorno y revisar las secciones 0 a 2;
- escribir el código de `grupo01/` (DT, IQL, evaluador por lotes, experimentos) y sus tests;
- correr los experimentos;
- redactar la mayor parte de los textos del notebook: formulación del MDP y secciones 3 a 10, incluidas las respuestas de la sección 9 y dos análisis que las apoyan;
- armar el borrador del reporte;
- armar una guía de estudio personal para la explicación individual, que no forma parte de la entrega.

**Qué decidimos nosotros.** [COMPLETAR. Por ejemplo: seguir con Goodreads, entrenar en una PC con GPU, trabajar sobre una copia del notebook original, pedir la revisión contra la consigna.]

**Qué se comprobó.**
- Pasan los 39 tests: 19 del protocolo y 20 del grupo (última corrida: 1/12/2026).
- El evaluador por lotes da, sesión por sesión, lo mismo que `protocolo.evaluar.evaluate`.
- Las líneas base coinciden con la tabla del protocolo para Goodreads.
- El notebook se ejecuta completo, sin errores.
- El retorno pedido y los hiperparámetros de IQL se eligieron en validación (`seleccion.json`).
- Las cifras del reporte coinciden con las salidas del notebook.
- El notebook se revisó sección por sección contra la consigna, la guía y la rúbrica.
- [COMPLETAR: qué revisó cada integrante por su cuenta. Por ejemplo: leer el código de un modelo, reejecutar el notebook o rehacer una cuenta.]

**Qué no se comprobó.**
- No se barrieron los hiperparámetros del DT. El barrido de IQL usó una sola semilla, y las configuraciones quedaron casi empatadas.
- En las pruebas cortas del comienzo, el script mostraba también el normalizado en test. Los cambios del DT se decidieron por la pérdida, pero en esa etapa test no quedó sin mirar.
- La IA propuso las referencias de la sección 10. [COMPLETAR: si se verificaron contra las fuentes.]
