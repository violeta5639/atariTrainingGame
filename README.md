# Entrenamiento con Proximal Policy Optimization en Atari Mario Bros (aprendizaje por Refuerzo)

Agente de Aprendizaje por Refuerzo Profundo para la version de Atari de Mario Bros (juego infinito hasta quedarte sin vidas en vez de nivel clasico, ganas puntos golpeando las plataformas desde abajo para voltear a los enemigos (10 pts) y luego subiendo a patearlos fuera de la pantalla antes de que se levanten (800 pts), además de recoger las monedas que aparecen.)

## Arquitectura y Funcionamiento

* **Algoritmo:** PPO (*Proximal Policy Optimization*) mediante `Stable-Baselines3`.
* **Política Visual (`CnnPolicy`):** Red neuronal convolucional que procesa pilas de 4 fotogramas consecutivos en escala de grises (`84x84x4`) para inferir posición, dirección y velocidad de los elementos en pantalla.
* **Entrenamiento Paralelo:** Ejecución simultánea de 8 instancias del entorno (`SubprocVecEnv` / `make_atari_env`) aceleradas por GPU mediante PyTorch + CUDA.

## Estructura del Proyecto

```text
retro-rl/
├── train.py            # Script de entrenamiento paralelo en GPU
├── watch.py            # Visualización en tiempo real del agente entrenado
├── requirements.txt    # Dependencias del proyecto
├── .gitignore          # Exclusión de entornos, logs y modelos pesados
└── README.md           # Documentación