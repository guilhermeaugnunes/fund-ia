"""Script standalone para treinar Marvin (Q-Learning tabular) sem depender do notebook."""

import sys
from pathlib import Path

RAIZ_TP3 = Path(__file__).resolve().parent
if str(RAIZ_TP3) not in sys.path:
    sys.path.insert(0, str(RAIZ_TP3))

import numpy as np

from src.agente import AgenteQLearning, criar_agenda_epsilon
from src.ambiente import Ambiente
from src.treinamento import extrair_tabela_politica, media_movel, treinar_marvin


def main() -> None:
    alpha = 0.1
    gamma = 0.9
    n_episodios = 500
    horizonte = 1000
    seed = 42

    env = Ambiente(tamanho=50, dens_lixo=0.20, dens_parede=0.10, seed=seed)
    agente = AgenteQLearning(alpha=alpha, gamma=gamma, q0=0.0, seed=seed)
    agenda = criar_agenda_epsilon(
        "exponencial",
        epsilon_0=1.0,
        epsilon_min=0.01,
        decaimento=0.99,
    )

    print(f"Iniciando treinamento de Marvin: K={n_episodios} episódios, H={horizonte} passos...")
    hist = treinar_marvin(
        env,
        agente,
        agenda,
        n_episodios=n_episodios,
        horizonte=horizonte,
    )

    recompensas = hist["recompensas"]
    mm20 = media_movel(recompensas, janela=20)

    print("\n=== Evolução por blocos de 50 episódios ===")
    for i in range(0, n_episodios, 50):
        bloco = recompensas[i : i + 50]
        lixos = hist["lixos_coletados"][i : i + 50]
        print(
            f"Episódios {i + 1:>3}-{i + 50:>3} | "
            f"Recomp. média: {np.mean(bloco):>7.2f} | "
            f"MM20 final: {mm20[i + 49]:>7.2f} | "
            f"Lixos/ep.: {np.mean(lixos):>5.1f}"
        )

    print("\n=== Resumo Final do Treinamento ===")
    print(f"Recompensa média (últimos 50 ep.): {np.mean(recompensas[-50:]):.2f}")
    print(f"Melhor episódio                  : {np.max(recompensas):.1f}")
    print(f"Q-table visitada                 : {hist['fracao_visitada']:.2%}")

    caminho_qtable = RAIZ_TP3 / "q_table_marvin.npy"
    np.save(caminho_qtable, agente.q_table)
    print(f"Q-table salva em                 : {caminho_qtable}")

    tabela = extrair_tabela_politica(agente)
    com_lixo = sorted(
        [row for row in tabela if row["quintupla"][0] == 1],
        key=lambda x: x["visitas_estado"],
        reverse=True,
    )[:5]
    print("\n=== Amostra da Política Aprendida (c_atual = lixo, top 5) ===")
    for row in com_lixo:
        print(
            f"s={row['estado_idx']:>3} {row['estado_str']:<42} -> "
            f"{row['acao_nome']:<9} (Q_max={row['q_max']:.2f})"
        )


if __name__ == "__main__":
    main()
