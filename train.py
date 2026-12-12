#listo para juegos
import gymnasium as gym
import ale_py
#tipo de aprendizaje por refuerzo ppo (proximal policy optimization) ideal para juegos
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

gym.register_envs(ale_py)

NombreDelJuego = "ALE/MarioBros-v5"
NombreDelModelo = "ppoMariobros"

if __name__ == "__main__":
    #n_envs ejecuta 8 partidas independientes a la vez
    env = make_atari_env(NombreDelJuego, n_envs=8, seed=42)
    #numero de fotogramas que apilo para ver como se mueven los personajes y enemigos
    env = VecFrameStack(env, n_stack=4)

    model = PPO(
        "CnnPolicy",
        env,
        verbose=1,
        device="cuda",
        learning_rate=2.5e-4,
        #numero de pasos antes de parar
        n_steps=128,
        batch_size=256,
        n_epochs=4,
        tensorboard_log="./logs/"
    )

    #pongo en marcha el ciclo completo
    model.learn(total_timesteps=1_500_000)
    model.save(NombreDelModelo)
    env.close()