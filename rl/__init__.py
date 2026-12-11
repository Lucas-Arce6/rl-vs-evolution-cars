"""Lo nuevo del Proyecto 3: el auto del Proyecto 1 aprendiendo por premios.

- config.py: las perillas del entorno (cuánto vale cada moneda, la multa por chocar...).
- pilot.py: el piloto es un cerebro del Proyecto 1 (las mismas cuentas, los mismos 74 números).
- reward.py: el premio, una moneda por cada pedacito de pista nueva.
- episodes.py: N intentos a la vez sobre los autos del Proyecto 1 (choque, comisario, tiempo).
- env.py: el entorno de un auto, en el formato estándar de Gymnasium.
- vec_env.py: la planilla de muchos autos juntos, para entrenar rápido con Stable-Baselines3.
- render_reward.py: el dibujo de "manejar vos y ver el premio".

El paquete `autos/` es una copia exacta del Proyecto 1 y no se edita acá.
"""
