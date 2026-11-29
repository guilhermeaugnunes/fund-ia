# Documentação do Agente Marvin — Q-Learning Tabular (TP3)

Este documento descreve a arquitetura, a modelagem do espaço de estados e ações, a estrutura dos módulos e as instruções de uso do agente **Marvin**, implementado para o **Trabalho Prático III — Controle de um Robô Coletor de Lixo com Aprendizado por Reforço (Q-Learning)**.

---

## 1. Decisões de Arquitetura Adotadas

| # | Decisão | Escolha Adotada | Justificativa |
|---|---------|-----------------|---------------|
| **1** | **Estrutura da Q-table e Visitas** | Matriz densa `numpy.ndarray` $(162 \times 7)$ em `float64` + matriz auxiliar `visitas` $(162 \times 7)$ em `int64` | Acesso $O(1)$ por índice inteiro, vetorização nativa (`np.max`), baixo consumo de memória (1.134 entradas) e aderência literal ao formato matricial $\|\mathcal{S}\| \times \|\mathcal{A}\|$. |
| **2** | **Mapeamento de Estados** | Codificação posicional em base mista (`0..161`) alinhada a `Ambiente.observar()`, com funções puras de codificação/decodificação | Compatibilidade direta com `tp3/src/ambiente.py` sem camada de tradução no loop crítico e reversibilidade exata para inspeção da política na Tarefa 5. |
| **3** | **Desempate no `argmax`** | Desempate aleatório uniforme entre todas as ações que atingem $\max_a \hat{Q}^*(s, a)$ | Elimina o viés sistemático em direção à ação `0` (`norte`) quando há empates iniciais ou em estados pouco visitados. |
| **4** | **Inicialização da Q-table ($Q_0$)** | Inicialização neutra ($Q_0 = 0{,}0$) para todo $(s, a)$ | Não introduz viés artificial e permite observar o efeito puro de $\epsilon$ nos experimentos da Tarefa 4 (especialmente $\epsilon = 0$). |
| **5** | **Agendas de $\epsilon$ e Aleatoriedade** | Estratégias configuráveis (`constante`, `exponencial`, `harmonica`) + `np.random.default_rng(seed)` dedicado no agente | Desacopla o decaimento de $\epsilon_k$ do loop de treino e garante reprodutibilidade independente entre agente e ambiente. |
| **6** | **Organização do Código** | Módulos Python em `tp3/src/` + testes automatizados em `tp3/tests/` | Segue o padrão do repositório, permite validação contínua com `pytest` e facilita a importação direta no notebook `.ipynb` entregável. |

---

## 2. Lógica de Mapeamento: 162 Estados $\times$ 7 Ações

### 2.1 Espaço de Estados ($\|\mathcal{S}\| = 162$)
Marvin possui percepção estritamente local dada pela quíntupla:
$$s = (c_{\text{atual}}, c_N, c_S, c_L, c_O)$$
onde:
* $c_{\text{atual}} \in \{0: \text{vazio},\; 1: \text{lixo}\}$ (2 possibilidades, pois Marvin nunca ocupa uma parede);
* $c_N, c_S, c_L, c_O \in \{0: \text{vazio},\; 1: \text{lixo},\; 2: \text{parede}\}$ ($3^4 = 81$ possibilidades; bordas da grade são percebidas como `parede`).

Logo, $\|\mathcal{S}\| = 2 \cdot 3^4 = 162$ estados. A conversão bidirecional entre a quíntupla e o índice inteiro $\text{idx} \in \{0, \dots, 161\}$ usa base mista:
$$\text{idx} = 81 \cdot c_{\text{atual}} + 27 \cdot c_N + 9 \cdot c_S + 3 \cdot c_L + c_O$$
A decodificação inversa (`decodificar_estado`) recupera os cinco componentes por divisões inteiras sucessivas (`divmod` por `81`, `27`, `9` e `3`).

### 2.2 Espaço de Ações ($\|\mathcal{A}\| = 7$)
As colunas da Q-table correspondem aos índices fixos definidos em `Ambiente`:

| Índice | Ação | Efeito / Recompensa Associada |
|-------:|------|-------------------------------|
| `0` | `norte` | Desloca $(0, -1)$. Se atingir parede ou borda: permanece parado e recebe `-5`; caso contrário: `0`. |
| `1` | `sul` | Desloca $(0, +1)$. Mesma regra de colisão (`-5`) ou movimento válido (`0`). |
| `2` | `leste` | Desloca $(+1, 0)$. Mesma regra de colisão (`-5`) ou movimento válido (`0`). |
| `3` | `oeste` | Desloca $(-1, 0)$. Mesma regra de colisão (`-5`) ou movimento válido (`0`). |
| `4` | `aleatoria` | Única ação estocástica: sorteia uniformemente ($p = 0{,}25$) uma das 4 direções cardeais. |
| `5` | `parado` | Permanece na célula atual com recompensa `0`. |
| `6` | `coletar` | Se $c_{\text{atual}} = \text{lixo}$: remove o lixo e recebe `+10`. Se $c_{\text{atual}} = \text{vazio}$: recebe `-1`. |

Total de entradas da Q-table: $162 \times 7 = 1134$.

### 2.3 Regra de Atualização (Q-Learning) e Horizonte Fixo
A cada transição $(s, a, r, s')$, o agente atualiza:
$$\hat{Q}^*(s, a) \leftarrow (1 - \alpha)\hat{Q}^*(s, a) + \alpha \left[ r + \gamma \max_{a' \in \mathcal{A}} \hat{Q}^*(s', a') \right]$$
Como os episódios têm horizonte fixo $H = 1000$ passos e **não possuem estado terminal**, o termo futuro $\gamma \max_{a'} \hat{Q}^*(s', a')$ é mantido inclusive no passo $t = H$.

---

## 3. Estrutura do Código Implementado

* `tp3/src/ambiente.py` *(base pré-existente)*: simulador da grade $50 \times 50$ (`Ambiente`) com `reset()`, `observar()` e `step(acao)`.
* `tp3/src/agente.py`:
  * `codificar_estado`, `decodificar_estado`, `formatar_estado`: manipulação da quíntupla perceptual e índices `0..161`.
  * `criar_agenda_epsilon(tipo, ...)`: retorna $\epsilon_k$ para `"constante"`, `"exponencial"` ($\max(\epsilon_{\min}, \epsilon_0 d^k)$) ou `"harmonica"` ($\max(\epsilon_{\min}, 1/k)$).
  * `AgenteQLearning`: mantém `q_table (162, 7)` e `visitas (162, 7)`, implementa `selecionar_acao(estado, epsilon)` ($\epsilon$-greedy com desempate aleatório), `atualizar(...)`, `fracao_visitada()` e `obter_politica()`.
* `tp3/src/treinamento.py`:
  * `executar_episodio(env, agente, epsilon, horizonte=1000)`: executa 1 episódio e contabiliza recompensa, lixos coletados, coletas inválidas e movimentos inválidos.
  * `treinar_marvin(env, agente, agenda_epsilon, n_episodios=500, horizonte=1000)`: executa $K$ episódios e retorna histórico completo em arrays NumPy.
  * `media_movel(valores, janela=20)`: calcula a média móvel para suavizar curvas de aprendizado.
  * `executar_varredura_epsilon(...)` e `comparar_agendas_epsilon(...)`: funções prontas para os experimentos da Tarefa 4(a) e Tarefa 4(b).
  * `extrair_tabela_politica(agente)`: retorna a lista completa dos 162 estados com quíntupla formatada, melhor ação, $Q_{\max}$ e total de visitas para a Tarefa 5.
* `tp3/tests/test_agente.py` e `tp3/tests/test_integracao.py`: testes unitários e de integração validando codificação, regra TD, desempate, agendas de $\epsilon$ e treinamento integrado com `Ambiente`.

---

## 4. Como Utilizar

### 4.1 Exemplo de Treinamento e Análise (Python / Notebook)
```python
from src.ambiente import Ambiente
from src.agente import AgenteQLearning, criar_agenda_epsilon
from src.treinamento import (
    treinar_marvin,
    media_movel,
    executar_varredura_epsilon,
    comparar_agendas_epsilon,
    extrair_tabela_politica,
)

# 1. Treinamento padrão (Tarefa 3: K=500, H=1000)
env = Ambiente(tamanho=50, dens_lixo=0.20, dens_parede=0.10, seed=42)
agente = AgenteQLearning(alpha=0.1, gamma=0.9, q0=0.0, seed=42)
agenda = criar_agenda_epsilon("exponencial", epsilon_0=1.0, epsilon_min=0.01, decaimento=0.99)

historico = treinar_marvin(env, agente, agenda, n_episodios=500, horizonte=1000)
curva_suavizada = media_movel(historico["recompensas"], janela=20)
print(f"Fração da Q-table visitada: {historico['fracao_visitada']:.2%}")

# 2. Experimentos de exploração (Tarefa 4)
resultados_4a = executar_varredura_epsilon(alpha=0.1, gamma=0.9)
resultados_4b = comparar_agendas_epsilon(alpha=0.1, gamma=0.9)

# 3. Extração da política aprendida (Tarefa 5)
tabela_politica = extrair_tabela_politica(agente)
```

### 4.2 Execução dos Testes Automatizados
A partir do diretório `tp3/`:
```bash
python -m pytest -v
```
