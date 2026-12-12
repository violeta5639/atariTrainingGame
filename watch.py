import time
import gymnasium as gym
import ale_py
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

gym.register_envs(ale_py)

NombreDelJuego = "ALE/MarioBros-v5"
NombreDelModelo = "ppoMariobros"

if __name__ == "__main__":
    #para poder ver el juego
    env = make_atari_env(
        NombreDelJuego,
        #en este caso solo abrimos uno
        n_envs=1,
        seed=42,
        #para abrir la ventana grafica
        env_kwargs={"render_mode": "human"}
    )
    env = VecFrameStack(env, n_stack=4)

    model = PPO.load(NombreDelModelo)
    obs = env.reset()

    for _ in range(5000):
        #le pasa la imagen actual a la red neuronal
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, info = env.step(action)
        time.sleep(0.02) #para poder observar lo q hace

    env.close()