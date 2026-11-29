# TP3 — Controle de um Robô Coletor de Lixo (Marvin) com Q-Learning

Implementação do agente inteligente **Marvin** utilizando **Q-Learning tabular** ($|\mathcal{S}| = 162$ estados $\times$ $|\mathcal{A}| = 7$ ações) em uma grade $50 \times 50$, referente ao Trabalho Prático III de Fundamentos de Inteligência Artificial (UFMG).

---

## Estrutura do Projeto (`tp3/`)

```text
tp3/
├── src/
│   ├── ambiente.py          # Simulador da grade 50x50 (Ambiente)
│   ├── agente.py            # AgenteQLearning, mapeamento 0..161 e agendas de epsilon
│   └── treinamento.py       # Loop de episódios, métricas e experimentos (Tarefas 3, 4 e 5)
├── tests/
│   ├── test_ambiente.py     # Testes do simulador
│   ├── test_agente.py       # Testes do agente, Q-table, TD e agendas
│   └── test_integracao.py   # Testes integrados Ambiente + Agente
├── docs/
│   ├── relatorio_pessoa1.md
│   └── guia_notebook_antigravity.md
├── marvin_qlearning.ipynb   # Notebook principal com gráficos e experimentos (Entregável 1)
├── treinar_marvin.py        # Script standalone para treinar Marvin via terminal
├── rodar_1_episodio.py      # Script rápido para testar 1 episódio (1000 passos)
└── pyproject.toml
```

---

## Pré-requisitos e Instalação

1. Certifique-se de ter **Python 3.13+** instalado.
2. Na pasta `tp3/`, instale as dependências necessárias (`numpy`, `matplotlib`, `pytest` e `ipykernel` para rodar o notebook):

```bash
pip install numpy matplotlib pytest ipykernel
```

*(Caso utilize `uv` compatível com sua máquina, você também pode usar `uv sync`.)*

---

## Como Abrir e Executar o Notebook (`marvin_qlearning.ipynb`)

1. Abra o arquivo `tp3/marvin_qlearning.ipynb` no **VS Code**, **Antigravity IDE** ou **JupyterLab**.
2. No canto superior direito do editor, clique em **Select Kernel** (*Selecionar Kernel*) e escolha o ambiente Python onde você instalou `numpy`, `matplotlib` e `ipykernel`.
3. Clique em **Run All** (*Executar Tudo*) na barra superior do notebook.
   * A primeira célula configura automaticamente o `sys.path` para importar os módulos de `src/`.
   * As células seguintes executam os treinamentos das **Tarefas 3, 4 e 5**, exibindo tabelas e gráficos.

### Solução rápida de problemas no notebook
* **`ModuleNotFoundError: No module named 'src'`**: execute a primeira célula do notebook antes das demais (use **Run All**).
* **`ModuleNotFoundError: No module named 'matplotlib'` (ou `'numpy'`)**: o kernel selecionado não tem os pacotes instalados. Troque o kernel no canto superior direito ou rode `%pip install numpy matplotlib` em uma célula e reinicie o kernel (**Restart**).
* **`NameError`**: ocorre quando uma célula anterior falhou ou não foi executada. Corrija a primeira célula e clique em **Restart → Run All**.

Para mais detalhes, consulte [docs/guia_notebook_antigravity.md](docs/guia_notebook_antigravity.md).

---

## Execução via Terminal (Sem Notebook)

Se preferir rodar ou testar diretamente pelo terminal a partir da pasta `tp3/`:

* **Testar 1 episódio completo ($H = 1000$ passos):**
  ```bash
  python rodar_1_episodio.py
  ```
* **Treinar Marvin ($K = 500$ episódios) e salvar a Q-table (`q_table_marvin.npy`):**
  ```bash
  python treinar_marvin.py
  ```
* **Executar a suíte de testes automatizados:**
  ```bash
  python -m pytest -v
  ```
