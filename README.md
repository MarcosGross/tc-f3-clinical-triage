# Triagem de urgência de laudos médicos

[![CI](https://github.com/MarcosGross/tc-f3-clinical-triage/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MarcosGross/tc-f3-clinical-triage/actions/workflows/ci.yml)

Tech Challenge da Fase 3 da Pós Tech em Machine Learning Engineering (FIAP), grupo **Os Outliers**.

O projeto classifica textos médicos em três níveis de urgência (`normal`, `atencao` e `urgente`) com um modelo de texto leve. O foco é o ciclo de vida do modelo em produção, não a sofisticação do classificador.

**Estado atual:** dados, modelo baseline, API em Docker e CI prontos. Orquestração, monitoramento e otimização com ONNX entram nas próximas etapas.

## Premissa do projeto

> **O modelo não lê a gravidade do texto.** Ele aprende a categoria da condição médica, e nós assumimos uma urgência para cada categoria. Isso é uma premissa de projeto, não uma regra clínica, e não deve ser usado para decisões sobre pacientes.

O dataset não traz urgência. O grupo definiu este mapeamento:

| Urgência | Condições de origem |
|---|---|
| `urgente` | Cardiovascular diseases |
| `atencao` | Neoplasms, Nervous system diseases |
| `normal` | Digestive system diseases, General pathological conditions |

### Limite conhecido: há casos graves em todas as categorias

**Uma doença digestiva pode ser uma emergência**, como uma hemorragia ou uma perfuração. Do mesmo modo, uma condição cardiovascular pode estar estável. O mapeamento por categoria não distingue esses casos: `normal` significa "categoria sem prioridade nesta premissa", e não "paciente sem risco".

O próprio dataset mostra o tamanho do problema. Dos 1.174 textos digestivos que ficam como `normal`, 269 (22,9%) citam ao menos um termo associado a gravidade[^termos]. Citar o termo não prova urgência, porque o texto pode tratar de prevenção ou de um estudo, mas indica que a categoria sozinha não basta.

**Por que não corrigimos com regras.** Marcar como `urgente` todo texto com esses termos trocaria uma suposição por outra, também sem validação clínica. Como o dataset não traz gravidade, não haveria como medir se o resultado melhorou.

**O que reduz o risco hoje.** Quando um texto aparece em mais de uma categoria, vale a maior urgência: 320 dos 1.494 textos digestivos sobem para `atencao` ou `urgente` por essa regra.

**O que seria preciso para uso real.** Laudos com urgência anotada por profissionais de saúde, novo treino e validação com esses rótulos, e revisão humana das classificações, inclusive das `normal`. O restante do projeto (API, retreino e monitoramento) não depende do mapeamento e continuaria válido.

[^termos]: Busca por *hemorrhage*, *bleeding*, *perforation*, *obstruction*, *sepsis*, *septic*, *shock*, *emergency*, *life-threatening* e *fatal*, com variações.

## Dados

Usamos o [Medical Abstracts TC Corpus](https://huggingface.co/datasets/TimSchopf/medical_abstracts), de Schopf, Braun e Matthes ([artigo](https://doi.org/10.1145/3582768.3582795)), com licença CC BY-SA 3.0. São 14.438 linhas em 5 categorias. O download é preso a um commit do dataset, e cada arquivo tem o SHA-256 conferido.

**Textos repetidos.** As 14.438 linhas correspondem a 11.227 textos únicos. Há 2.929 textos repetidos com condições diferentes e, em 2.315 deles, as condições levam a urgências diferentes. Mantemos uma linha por texto, com a **maior urgência**, porque na triagem deixar passar um caso urgente custa mais que um alarme falso.

**Split próprio.** No split oficial, 1.010 das 2.888 linhas de teste têm o mesmo texto no treino, o que inflaria as métricas. Por isso juntamos os dois conjuntos, removemos as repetições e refizemos a divisão, estratificada e com seed 42:

| Conjunto | Textos | `normal` | `atencao` | `urgente` |
|---|---|---|---|---|
| Treino | 8.981 | 2.854 | 3.686 | 2.441 |
| Teste | 2.246 | 714 | 922 | 610 |

**Limitação.** Os textos são resumos de artigos científicos em inglês, não laudos hospitalares. O desempenho em laudos reais, ou em português, não foi medido.

## Baseline

Comparamos dois classificadores sobre o mesmo TF-IDF, com validação cruzada de 5 folds só no treino (média ± desvio padrão):

| Classificador | Accuracy | F1 macro | Recall de `urgente` |
|---|---|---|---|
| Random Forest | 0,786 ± 0,012 | 0,787 ± 0,012 | **0,885 ± 0,012** |
| **Regressão logística** (escolhida) | **0,820 ± 0,014** | **0,822 ± 0,014** | 0,848 ± 0,022 |

O enunciado sugere Random Forest ou um modelo leve similar. Escolhemos a regressão logística pelo F1 macro, critério definido antes da comparação. Em troca, ela tem recall de `urgente` menor.

O conjunto de teste foi usado só depois da escolha. Nele, a regressão logística teve accuracy de **0,818** e F1 macro de **0,818**:

| Real ↓ / Previsto → | `normal` | `atencao` | `urgente` | Recall |
|---|---|---|---|---|
| `normal` | 567 | 99 | 48 | 0,794 |
| `atencao` | 129 | 771 | 22 | 0,836 |
| `urgente` | 76 | 35 | 499 | 0,818 |

O erro mais caro são os 76 textos urgentes (12,5%) classificados como `normal`. As métricas medem o acerto em relação à premissa acima, não à gravidade clínica.

Os valores completos estão em [reports/baseline_metrics.json](reports/baseline_metrics.json).

## Arquitetura de deploy

**Decisão:** inferência em tempo real, com a API em contêiner no Google Cloud Run. É uma decisão teórica: o projeto roda localmente e não foi publicado na nuvem.

### Tempo real ou batch

| Critério | Tempo real | Batch |
|---|---|---|
| Espera de um caso urgente | Classificado assim que o laudo é emitido | Aguarda o próximo lote |
| Padrão de uso | Um laudo por vez, ao longo do dia | Muitos laudos de uma vez |
| Custo | Exige um serviço sempre disponível | Paga só durante o processamento |

Escolhemos tempo real porque a triagem existe para antecipar os casos urgentes, e esperar um lote anula esse benefício. A latência não é obstáculo: o p95 local foi de 8,10 ms. O batch continua útil para reclassificar laudos antigos depois de um retreino.

### Por que Cloud Run

| Opção | A favor | Contra |
|---|---|---|
| **Google Cloud Run** (escolhida) | Executa o mesmo contêiner, escala conforme a demanda e não exige administrar servidores | Sem instância mínima, a primeira chamada após um período ocioso é mais lenta |
| Azure Container Apps | Proposta parecida, e boa opção se o hospital já usa Microsoft | Mais configuração inicial para uma única API |
| AWS ECS Fargate | Mais controle sobre rede e execução | Mais componentes para montar: cluster, serviço, rede e balanceador |

O modelo é leve, usa só CPU e a API não guarda estado. Kubernetes ou máquinas dedicadas trariam operação extra sem ganho para esse caso.

### Desenho proposto

```mermaid
flowchart LR
    H[Sistema do hospital] -->|HTTPS autenticado| R[Cloud Run: API]
    G[GitHub Actions] -->|imagem| A[Artifact Registry]
    A --> R
    T[Airflow: retreino] -->|modelo| B[Cloud Storage]
    B -->|volume somente leitura| R
    R -->|métricas| M[Managed Service for Prometheus]
    M --> D[Grafana]
```

- **Modelo:** fica em um bucket, [montado como volume](https://docs.cloud.google.com/run/docs/configuring/services/cloud-storage-volume-mounts) somente leitura, como o `models/` local. A API carrega o modelo na subida, então publicar um modelo novo exige criar uma nova revisão do serviço, sem refazer a imagem.
- **Disponibilidade:** pelo menos [uma instância mínima](https://docs.cloud.google.com/run/docs/configuring/min-instances) ativa, para um laudo urgente não esperar a API iniciar. Isso tem custo fixo, que não estimamos.
- **Reversão:** se uma versão piorar, o tráfego [volta para a revisão anterior](https://docs.cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration). Para isso funcionar também com o modelo, cada versão dele precisa de um caminho próprio no bucket.
- **Monitoramento:** o [coletor do Prometheus](https://docs.cloud.google.com/run/docs/monitoring-managed-prometheus-sidecar) roda ao lado da API e lê as mesmas métricas usadas localmente.

### Dados sensíveis

Laudos são dados de saúde, sensíveis pela LGPD. Em produção, o serviço exigiria:

- região `southamerica-east1` (São Paulo), para processar os dados no Brasil;
- acesso autenticado, já que a API local não tem autenticação;
- nenhum texto de laudo nos logs ou nas métricas.

Isso não substitui a avaliação jurídica e de segurança do hospital.

## Como rodar

Requer Python 3.12 e, na primeira execução, internet para baixar o dataset (cerca de 9,6 MB).

Windows (PowerShell):

```powershell
git clone https://github.com/MarcosGross/tc-f3-clinical-triage.git
cd tc-f3-clinical-triage
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Linux ou macOS:

```bash
git clone https://github.com/MarcosGross/tc-f3-clinical-triage.git
cd tc-f3-clinical-triage
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Com o ambiente ativo:

| Comando | O que faz |
|---|---|
| `python -m triage.data` | Baixa os dados e mostra a distribuição de cada conjunto |
| `python -m triage.train` | Compara os modelos, salva o escolhido em `models/` e as métricas em `reports/` |
| `python -m uvicorn triage.api.app:app` | Sobe a API em `http://127.0.0.1:8000` (exige o modelo treinado) |
| `python -m pytest` | Roda os testes, sem acessar a rede |
| `python -m ruff check .` | Verifica o estilo do código |

## API

| Rota | Função |
|---|---|
| `POST /predict` | Recebe `{"text": "..."}` e devolve a urgência e a probabilidade de cada nível |
| `GET /health` | Responde 200 quando a API está no ar com o modelo carregado |
| `GET /docs` | Documentação interativa, onde dá para testar as rotas |

Exemplo de resposta do `/predict`:

```json
{
  "urgency": "urgente",
  "probabilities": {"normal": 0.004, "atencao": 0.001, "urgente": 0.995}
}
```

Texto vazio ou com mais de 20.000 caracteres recebe 422. O modelo é carregado uma vez, na subida: se ele não existir, a API não inicia.

### Com Docker

O modelo não faz parte da imagem: ele entra por volume, para que um retreino não exija novo build. Por isso, treine antes com `python -m triage.train`.

```bash
docker build -t clinical-triage-api .
```

Windows (PowerShell):

```powershell
docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models:ro" clinical-triage-api
```

Linux ou macOS:

```bash
docker run --rm -p 8000:8000 -v "$PWD/models:/app/models:ro" clinical-triage-api
```

A API responde em `http://127.0.0.1:8000`. O contêiner roda com usuário sem privilégios.

## Latência de base

Tempo de resposta do `POST /predict` com a API em Docker e o modelo sklearn, medido no cliente:

| p50 | p95 | p99 | Média |
|---|---|---|---|
| 4,14 ms | 8,10 ms | 11,06 ms | 4,64 ms |

São 1.000 requisições em sequência, uma por vez, com textos do conjunto de teste e após 50 de aquecimento. O valor inclui a rede entre a máquina e o contêiner (Docker Desktop no Windows 11), e não só a inferência. Os números variam conforme a máquina.

Para repetir, com o contêiner no ar:

```bash
python benchmarks/latency_http.py --label docker-sklearn
```

## Integração contínua

O workflow [`.github/workflows/ci.yml`](.github/workflows/ci.yml) roda no GitHub Actions a cada push, em pull requests para a `main` e sob demanda, pelo botão *Run workflow*. São três jobs em sequência: se um falha, os seguintes não rodam.

| Job | O que verifica |
|---|---|
| Lint | Erros, imports, docstrings e formatação, com Ruff |
| Testes | Treino de sanidade e testes de dados, modelo e API, com pytest |
| Build e teste da imagem | Build do Dockerfile e, no contêiner no ar, `/health`, uma predição válida, a rejeição de entrada inválida (422) e o usuário sem privilégios |

**Treino de sanidade.** O script `scripts/dummy_training.py` treina os dois classificadores com textos sintéticos, em segundos e sem baixar o dataset. Ele só mostra que o código de treino funciona, e não mede a qualidade do modelo. O modelo gerado leva o hash do commit e serve apenas para testar o contêiner.

**Versões travadas.** O CI instala as versões exatas do `poetry.lock`. Quem mudar uma dependência no `pyproject.toml` precisa atualizar esse arquivo, ou o CI falha:

```bash
python -m pip install pipx
python -m pipx run poetry==2.5.4 lock
```

Para o dia a dia, a instalação com `pip` descrita em [Como rodar](#como-rodar) continua valendo.

**Sem publicação.** A imagem é construída e testada, mas não é enviada a nenhum registro, porque o deploy na nuvem é uma decisão teórica neste projeto.

## Estrutura

```text
src/triage/
├── config.py    # seed, caminhos, versão do dataset e mapeamento de urgência
├── data.py      # download, rotulagem, remoção de repetições e split
├── text.py      # normalização de texto, comum a treino e inferência
├── predictor.py # interface única de predição
├── api/         # aplicação FastAPI
└── train.py     # comparação, avaliação e gravação do modelo
benchmarks/     # medição de latência
scripts/        # treino de sanidade usado no CI
tests/          # testes automatizados, sem acesso à rede
reports/        # métricas e latências versionadas
data/, models/  # gerados localmente, fora do git
```
