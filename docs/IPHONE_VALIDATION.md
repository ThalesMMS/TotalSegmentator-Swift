# Validação física no iPhone 13 Pro Max

Em 25/11/2026 o aparelho físico de referência do roadmap [#1](https://github.com/ThalesMMS/TotalSegmentator-Swift/issues/1)
passou a ser o **iPhone 13 Pro Max**, por decisão do dono do projeto: onde as issues dizem "iPad Pro M4", leia-se
este iPhone. As medições do iPad em [IPAD_BASELINE.md](IPAD_BASELINE.md) e em `validation/mlx/` ficam como
histórico; nenhuma delas é usada nos aceites abaixo.

O que está aqui é concordância de implementação e comportamento de execução, não validação clínica.

## Aparelho, toolchain e dados

| Item | Valor |
| --- | --- |
| Aparelho | iPhone 13 Pro Max (iPhone14,3), GPU Apple A15, memória unificada |
| `ProcessInfo.physicalMemory` | 5.913.853.952 bytes (5,51 GiB) |
| `recommendedMaxWorkingSetSize` | 4.294.983.680 bytes (4,0 GiB) |
| Limite do processo observado | cerca de 4,0 GiB (`os_proc_available_memory()` + footprint), com o entitlement `increased-memory-limit` |
| Sistema | iOS 27.2.1 (24B156) |
| Host | Xcode 27.2 (27B52), conexão por cabo |
| Builds | `BenchmarkApp` deste repositório em Release; IsiX `Isis DICOM Viewer` em Release (-O) com os hooks de teste de aparelho, sem cobertura de código |

O CT-461-A do protocolo do iPad era privado e não está mais disponível. No iPhone foram usadas séries públicas da
coleção de exemplos do OsiriX, importadas no app a partir do ZIP:

- **MELANIX** CT WB_Native_2mm, 512 × 512 × 1203, 0,98 × 0,98 × 1,5 mm (corpo inteiro, 40 blocos a 3 mm). É o
  caso principal: maior que o CT-461-A (512 × 512 × 461) em voxels e em blocos.
- **Cenovix** CT, 512 × 512 × 361, 0,59 × 0,59 × 0,5 mm (abdome).

Identificadores do aparelho, capturas de tela, rótulos e logs ficam no diretório privado `.mlx-validation`.
Os registros públicos estão em [`validation/mlx/iphone/`](../validation/mlx/iphone/).

## Host isolado (`BenchmarkApp`): operadores e rede

Registro: [`benchmark-host.json`](../validation/mlx/iphone/benchmark-host.json). O host passou a usar o ciclo de
vida por cenas (o iOS 27 encerra apps sem ele) e o mesmo entitlement de memória do IsiX.

- **App vazio:** três processos, pico de 17,6–17,7 MiB.
- **Operadores MLX 3D** (conv3d com padding e stride 2, convolução transposta stride 2, InstanceNorm com redução
  FP32, LeakyReLU, concatenação, média espacial), FP32 e FP16 misto, dois processos: todos passaram. O primeiro uso
  depois da instalação compila os kernels (2,29 s em FP32, 0,93 s em FP16); no processo seguinte, 26 e 14 ms.
- **Patch nominal 112 × 112 × 128, FP32, 20 forwards** contra o PyTorch oficial: 189.464.576 logits por forward, zero
  fora da tolerância `1e-4 + 1e-3·|ref|`, máx. |Δ| 1,03e-4, rótulos 100%. Memória ativa do MLX estável em 63,2 MiB
  após cada forward, cache 0, e 0 depois de descarregar. Pico do processo 1.462 MiB; 3,0–5,3 s por forward com a
  comparação.
- **Mesmo patch, FP16 misto:** rótulos 99,972% iguais, fora da tolerância FP32 como no iPad (resultado negativo
  esperado, registrado). Pico 818 MiB.

A conversão foi refeita num ambiente Python limpo com `requirements-mlx-export.txt`: os SHA-256 dos pesos FP32
(`036b0def…`) e FP16 (`f883c389…`) do Dataset297 são idênticos aos registrados.

## Protocolo de tempo e memória no viewer

Registro: [`melanix-protocol.json`](../validation/mlx/iphone/melanix-protocol.json). `scripts/ios_device_isis_protocol.py`
abre a série no IsiX, roda o `total fast` incluído pelo painel e coleta um relatório por execução, com amostragem
de 50 ms do footprint. Três processos frios e um processo com a chamada inicial mais dez repetições; cada
resultado salvo é apagado antes da próxima repetição e o footprint é medido depois desse descarte.

| Medida | Resultado | Meta |
| --- | --- | --- |
| Três chamadas frias | 114,0 / 109,5 / 127,1 s | ≤ 180 s |
| Dez repetições no mesmo processo | 139,5–153,0 s, mediana 145,5 s (estado térmico `serious`) | ≤ 180 s |
| Maior incremento sobre o início da chamada | 1.851 MiB | ≤ 2.048 MiB |
| Pico total do processo | 2.428–2.678 MiB em 12 das 13 conclusões; 3.394 MiB em uma fria | ≤ 3 GiB |
| Maior intervalo do amostrador | 54,2 ms | ≤ 100 ms |
| Rótulos | mesmo SHA-256 nas 13 conclusões | — |
| Residual após o descarte, 1ª concluída × 10ª | 1.060,9 → 1.049,3 MiB (−11,6 MiB) | ≤ 64 MiB |

Falhas e desvios, todos registrados:

- A primeira chamada do processo aquecido foi **recusada pela admissão** (2.272 MiB necessários, 2.192 livres): o
  viewer já ocupava 2.080 MiB. Não houve jetsam. Contra a mediana medida depois dessa recusa (961,7 MiB), o
  residual da décima repetição é +87,7 MiB.
- Uma chamada fria chegou a **3.394 MiB** de pico total: o viewer começou com 1.543 MiB. O incremento da segmentação
  ficou em 1.851 MiB. O teto de 3 GiB do envelope v1 foi substituído pela admissão contra o limite real do processo
  com reserva de 256 MiB (`process-limit-v4`, IsiX #2761, com o entitlement de memória ampliada); este run cabe nesse
  limite.
- **O footprint do viewer cresce com os resultados salvos da série aberta:** cada SEG salvo do MELANIX fica em
  memória (cerca de 250–500 MiB). Com dois ou três resultados salvos, a admissão recusa um novo `total fast` no
  iPhone, sem jetsam. Essa é a origem das recusas acima.
- **Regressão encontrada e corrigida:** desde a IsiX #3109 o viewer passava `managesSharedAllocator: false`, e o
  cache do MLX nunca era limitado durante a segmentação. O MELANIX, que concluía em setembro, passou a ser recusado
  no bloco 4/40 com 3,4–3,6 GiB de footprint. Agora a sessão limita e esvazia o cache enquanto segura a permissão
  exclusiva de GPU e devolve o limite do host ao descarregar (`MLXSegmentationSession`).

## Paridade com a referência

Registro: `parity` em [`isis-gates.json`](../validation/mlx/iphone/isis-gates.json). O rótulo exportado pelo app no
iPhone (`ISIS_NATIVE_SEGMENTATION_EXPORT_LABELS=1`) foi comparado voxel a voxel, com
`tools/mlx_device_labels_compare.py`, com a referência PyTorch CPU sem TTA de `tools/mlx_private_dicom_reference.py`
na mesma série DICOM:

| Série | Modelo | Voxels | Concordância | Dice mín. (≥ 100 voxels) | Estruturas ausentes |
| --- | --- | ---: | ---: | ---: | --- |
| MELANIX | `total fast` FP16 | 315.359.232 | 99,99676% | 0,99708 | nenhuma (114 de 114) |
| Cenovix | `total fast` FP16 | 94.633.984 | 99,97628% | 0,99694 | nenhuma (51 de 51) |
| Cenovix | `total` standard 1,5 mm, 5 partes, FP16 | 94.633.984 | 99,99482% | 0,99837 | nenhuma |

Os limites são os já fixados para FP16 (concordância ≥ 99,5%, Dice ≥ 0,99, nenhuma estrutura ausente). Para o
1,5 mm a referência é o `nnUNet_predict_image` do upstream fixado (`tools/mlx_preset_reference.py`) num NIfTI escrito
das mesmas intensidades.

## Overlay, gestos e ciclo de vida no aparelho

O XCUITest exige no iOS 27 uma confirmação no aparelho a cada execução ("Enable UI Automation"). Por isso o IsiX
ganhou cenários de autorun (`UITEST_AUTORUN_SCENARIO`) e o host captura a tela real composta com
`devicectl device capture screenshot`. Registro: `scenarios` em `isis-gates.json`.

- **Overlay** (`visual`): cortes inicial, final, médio e a 2/3; zoom 2×, zoom com pan, rotação de 90°, flip
  horizontal e vertical e reset, pelas mesmas chamadas do coordenador 2D que os gestos fazem. Nas dez capturas o
  overlay segue a anatomia: fígado, baço, rins, vértebra, músculos e fêmures sobre as estruturas, e os marcadores
  de orientação mudam com a rotação e os flips.
- **Cancelar** (`cancel`): estado "Cancelling" publicado em 0,14 ms, próximo quadro do display em 24,3 ms (meta
  ≤ 100 ms), worker encerrado em 157 ms. O resultado salvo anterior continua lá.
- **Outra série durante o run** (`series`): o run terminou como `seriesChanged`, a outra série não recebeu overlay
  e, de volta à série original, o resultado salvo continua lá.
- **Background real** (`background`): o host abre o Ajustes durante o run; a cena sai do primeiro plano, o run termina
  como `leftForeground` e o resultado salvo continua lá depois que o IsiX volta.
- **Estado térmico real:** a maioria dos runs aconteceu em `serious`, sem cancelamento, pela política atual (só
  `critical` cancela). `critical` não foi atingido.

### XCUITest com toques reais

Os dois gates de aparelho do IsiX (`ViewerToolMenuFlowUITests`, com `TEST_RUNNER_ISIS_DEVICE_GATE=1`) repetem o
ciclo de vida e o modo offline com toques, gestos e botões físicos, sem os hooks de cenário. Registro: `uiTests` em
`isis-gates.json`.

- **Ciclo de vida** (`test_totalSegmentator_deviceGateCancelSeriesSwitchAndBackground`): **aprovado** em 391 s. Um
  run concluído; um run cancelado pelo botão do painel, com o resultado salvo mantido; um run interrompido pela
  abertura de outra série pela lista, sem run nem overlay na outra série; um run interrompido pelo botão Home, com
  o app de volta ao primeiro plano sem run ativo e o resultado mantido.
- **Offline** (`test_totalSegmentator_deviceGateOfflineOverlayGesturesAndFilesImport`): o teste liga o modo avião
  e desliga o Wi‑Fi pelo Ajustes depois de abrir o exame (um build de desenvolvimento recém-instalado é verificado
  online na primeira abertura). Sem rede, o modelo incluído segmentou o MELANIX em 229 s e salvou 114 estruturas
  como série SEG. Em seguida o teste faz swipes, pinça, arrasto e duplo toque no viewer e abre o seletor do Files
  (em Avançado) até a pasta compartilhada pelo `BenchmarkApp` (`UIFileSharingEnabled`). Ao final, o teardown devolve
  o modo avião e o Wi‑Fi ao estado original e confere esse estado. A importação pela pasta ainda não concluiu no
  aparelho; ver `uiTests.offline` em `isis-gates.json`.

## Responsividade durante a inferência

Registro: `scrollDuringInference` em `isis-gates.json`. O autorun rola a série de 1203 cortes a cerca de 30 cortes
por segundo enquanto o `total fast` roda, e um `CADisplayLink` no run loop principal mede os intervalos de quadro
(60 Hz):

| Run | Quadros | Mediana | p95 | p99 | > 100 ms | Maior |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Antes da correção do início | 33.932 | 16,7 ms | 48,0 ms | 90,3 ms | 252 (0,74%) | 997 ms no início; 405 ms depois |
| Depois | 5.252 | 16,7 ms | 27,3 ms | 59,3 ms | 13 | 464 ms no início |

- Os quadros longos se agrupam no começo de cada bloco: a GPU é compartilhada entre a rede e a renderização. O
  trabalho pesado não roda no main actor.
- O início do run calculava no main actor a geometria de cada corte de origem para o reuso de resultados salvos
  (quase 1 s no MELANIX). Esse cálculo passou para fora do main actor.
- Rolar sem parar durante a inferência deixa o run 5–6× mais lento (563–733 s), porque a renderização disputa a GPU.
  O run "depois" foi recusado pela admissão no bloco 6, com dois resultados salvos da série na memória do viewer.

## Composição da memória no pico

Registro: `regionsAtPeak` em `isis-gates.json`. O amostrador percorre as regiões de memória virtual do processo uma
vez por segundo e guarda o inventário do maior footprint. No MELANIX, com 2,6 GiB de footprint:

- 1.458 MiB sujos em IOAccelerator (buffers Metal do MLX), maior região 703 MiB;
- 131,5 MiB em malloc grande (maior região 64 MiB), 72 MiB em malloc pequeno, 29 MiB em IOSurface.

Nenhuma região tem o tamanho do volume em Float64 (2.406 MiB) ou Float32 (1.203 MiB). Um trace do Instruments
(template Allocations, `scripts/ios_device_allocations.py`) também foi gravado no aparelho, mas o `xctrace export`
não exporta as tabelas desse instrumento; o inventário acima é a atribuição usada.

## 1,5 mm e seleção de estruturas

- **iPhone, Cenovix:** `total` standard com as cinco partes 291–295 instaladas no store do app concluiu em 76 s, com
  pico de 1.756 MiB.
- **iPhone, MELANIX de corpo inteiro:** recusado na preparação pela admissão (3.253 MiB necessários, 1.553 livres),
  sem jetsam. O 1,5 mm de corpo inteiro não cabe no limite deste aparelho com o viewer aberto; o 3 mm continua
  disponível e aprovado.
- **`roiSubset`** (`--roi_subset` do upstream) em `MLXPresetPipeline`: o `total fast` do mesmo modelo recorta a
  união das estruturas com 20 mm, só as partes que as preveem rodam e o resultado mantém só elas. No `example_ct`,
  com rim esquerdo e direito, fígado, baço e sacro, rodaram 3 dos 7 modelos (297, 291, 292). Contra o upstream com
  `--roi_subset` e `--robust_crop`: mesma caixa, FP32 idêntico em todos os voxels, FP16 99,99964% (Dice mín.
  0,99983). Registro: [`roi-subset-total-standard.json`](../validation/mlx/preset/roi-subset-total-standard.json).

## Reproduzir

```bash
python3 scripts/ios_device_benchmark.py --case operators --repetitions 2 --run-prefix iphone-operators
python3 scripts/ios_device_benchmark.py --skip-build --case nominal --iterations 20 \
  --model .mlx-models/v2/297-float32 --golden .mlx-models/golden-device --run-prefix iphone-nominal-fp32
python3 scripts/ios_device_isis_protocol.py --label melanix-protocol \
  --fixture ../DICOM_Example/Melanix_19711011_20060919.zip --cold 3 --warm 11
python3 scripts/ios_device_isis_protocol.py --label gate-visual --fixture ../DICOM_Example/Melanix_19711011_20060919.zip \
  --storage IsisIOSUITest-TSGates --cold 1 --scenario visual --task total.fast
python3 scripts/ios_device_isis_summarize.py .mlx-validation/isis/melanix-protocol --output summary.json \
  --executable-sha256 <SHA-256 do executável instalado>
```

O IsiX é compilado como em `Tools/Scripts/Performance/benchmark_swiftui_hot_paths.sh` (Release, hooks de teste,
sem cobertura). O aparelho e a equipe de assinatura ficam em `.mlx-validation/device/config.json`.
