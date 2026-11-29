"""Script simples para executar 1 episódio completo (H = 1000 passos) de Marvin."""

from src.agente import AgenteQLearning
from src.ambiente import Ambiente
from src.treinamento import executar_episodio


def main() -> None:
    env = Ambiente(tamanho=50, dens_lixo=0.20, dens_parede=0.10, seed=None)
    agente = AgenteQLearning(alpha=0.1, gamma=0.9, q0=0.0, seed=42)

    resultado = executar_episodio(env, agente, epsilon=0.1, horizonte=1000)

    print("=== Resultado de 1 Episódio Completo (H = 1000) ===")
    print(f"Recompensa total   : {resultado['recompensa_total']:.1f}")
    print(f"Lixos coletados    : {resultado['lixos_coletados']}")
    print(f"Coletas inválidas  : {resultado['coletas_invalidas']}")
    print(f"Movimentos inválidos: {resultado['movs_invalidos']}")
    print(f"Q-table visitada   : {agente.fracao_visitada():.2%}")


if __name__ == "__main__":
    main()
