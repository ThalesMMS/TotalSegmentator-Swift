# TotalSegmentator Swift

Inferência nativa do TotalSegmentator em Swift, **só com MLX** na GPU da Apple. O caminho implementado é o
modelo anatômico **total/fast, Dataset297, fold 0, 3 mm e 117 estruturas**, que o Isis DICOM Viewer usa e
salva como série SEG.

O motor CPU histórico (grafos nnU-Net, kernels BLAS, composição de tarefas, RPC, DICOM, ZIP e os adapters
Python) foi removido na issue #2751 do Isis-DICOM-Viewer: o pipeline de presets é exclusivamente MLX. O
código removido continua no histórico do Git, e a descrição da última entrega com ele está em
[`docs/history/README-0.4.md`](docs/history/README-0.4.md) e
[`docs/history/RELATORIO-0.4.md`](docs/history/RELATORIO-0.4.md).

## Estrutura

- `Sources/TotalSegmentatorCore`: tipos compactos que o pipeline MLX usa — configuração e plano de pré-processamento
  do nnU-Net (`CompactTaskConfiguration`, `PreprocessingPlan`, `NNUNetResampling`), pré-processamento de qualquer
  plano 3D de um canal e restauração dos rótulos (`CompactPreprocessing`, `CompactNormalization`,
  `CompactResampling`, `CompactLabelRestoration`), recorte pela região da tarefa (`CompactCrop`), combinação de partes (`CompactPartCombination`),
  pós-processamento na grade de trabalho (`CompactWorkingLabels`, `CompactPostprocessing`, `CompactComponents`,
  `CompactEllipsoid`), janela
  deslizante e acumulador em disco (`CompactSlidingWindow`, `SlidingWindow`, `DiskScoreAccumulator`), volumes (`CompactVolume`), terminologia
  SNOMED CT, nomes e cores por tarefa e rótulo (`LabelTerminology`, `Resources/LabelTerminology.json`), catálogo de tarefas (`TaskCatalog`), leitura de NIfTI para os
  validadores, SHA-256, `Affine`, erros e cancelamento.
- [`MLX/`](MLX/README.md): a rede (`TotalSegmentatorMLX`), o pipeline de volume e o orquestrador de preset
  (`TotalSegmentatorMLXPipeline`) e os validadores `ts-mlx-validate` e `ts-mlx-volume-validate`.
- `tools/`: gerador do catálogo de tarefas e da terminologia por tarefa (com as tabelas do TotalSegmentator e do
  SlicerTotalSegmentator vendorizadas em `tools/terminology/`), conversor MLX por dataset do catálogo (`prepare_mlx_model.py`, hashes
  fixados em `mlx_source_pins.json`), relatório de equivalência (`mlx_bundle_equivalence.py`) e as comparações com
  a referência (Python, só no Mac), entre elas a do pré-processamento por tipo de plano
  (`mlx_preprocessing_reference.py --plan-cases`) e a de um preset com recorte, como o upstream com
  `--robust_crop` (`mlx_preset_reference.py`), e a das regras de pós-processamento
  (`mlx_postprocessing_reference.py`). `register_mlx_bundle.py` registra no `ModelBundles.json` os bundles aceitos
  (origem `bundled`, `hosted` ou `imported`, licença `open` ou `licensed` tirada do catálogo de tarefas, e o
  endereço do release), e `publish_mlx_bundles.py` publica os bundles `hosted` em [ThalesMMS/TotalSegmentator-MLX](https://github.com/ThalesMMS/TotalSegmentator-MLX), com os
  textos de `tools/model_repository/`.
- `scripts/`: medições no iPhone com o Isis: host isolado (`ios_device_benchmark.py`), protocolo e cenários do viewer
  (`ios_device_isis_protocol.py`, `ios_device_isis_summarize.py`) e trace de alocações (`ios_device_allocations.py`).
- `BenchmarkApp/` e `DeviceUITests/`: sondas de desempenho no aparelho.
- `validation/mlx/`: registros datados das execuções MLX.

Veja [implementação, limites e evidências](docs/MLX_IOS_IMPLEMENTATION.md), a
[validação física no iPhone 13 Pro Max](docs/IPHONE_VALIDATION.md), a [matriz de entrega](docs/MLX_DELIVERY_MATRIX.md) e
[conversão dos pesos](docs/MLX_MODEL_CONVERSION.md). O ambiente Python offline está fixado em
`requirements-mlx-export.txt`.

## Catálogo de tarefas

`Sources/TotalSegmentatorCore/Resources/TaskCatalog.json` descreve as 53 tarefas do upstream como dado (issue
#2752 do Isis-DICOM-Viewer):

- **Identidade:** nome, grupo, modalidade, licença e disponibilidade (`supported`, ou `unsupported`/`excluded` com o
  motivo).
- **Perfis** `standard`/`fast`/`fastest`:
  - datasets na ordem das partes, trainer, plans, configuração nnU-Net, folds, reamostragem e passo da janela;
  - nas tarefas em partes, os rótulos de cada parte;
  - `unsupportedReason` num perfil que o Isis recusa numa tarefa suportada: o `fastest` do `total` e o `fast` e o
    `fastest` do `total_mr`, cujos modelos FP16 não passaram na equivalência com o upstream (issues #2767 e #2768).
- **Rótulos** finais da tarefa.
- **Recorte:**
  - o modelo de recorte que o Isis usa e o padrão do upstream, com a marcação quando diferem;
  - a margem configurada e a margem efetiva.
- **Pós-processamento** declarado.
- **Pesos:** a pasta e o release de cada dataset.

O gerador lê um checkout do upstream no commit fixado. Ele confere que as regras que o catálogo reproduz do código
(`python_api.py`, `nnunet.py`, `libs.py`) continuam lá e registra o commit e o SHA-256 de cada arquivo lido. O mesmo
commit produz os mesmos bytes:

```bash
python3 tools/generate_task_catalog.py --upstream ../../TotalSegmentator
```

O Isis se afasta do upstream em dois pontos, ambos registrados no catálogo:

- **Recorte:** as tarefas CT recortam com o Dataset297 (3 mm, o modo `--robust_crop` do upstream), e não com o
  298. O campo `differsFromUpstream` marca onde isso muda o modelo de recorte.
- **Passo:** o `total`/`total_mr` `fast` e `fastest` usam passo 0,5, com o qual o Dataset297 incluído foi
  validado. O upstream passou a usar 0,8 em todos os perfis do `total` no commit `fd81a3b`. O campo
  `upstreamStep` guarda o valor do upstream.

`TaskCatalog.bundled()` lê e valida o catálogo. A validação exige:

- rótulos únicos;
- partes que cobrem os rótulos da tarefa;
- recorte e refinamento apontando para outra tarefa do catálogo que prevê os rótulos pedidos;
- pesos listados para todo dataset, e publicados para as tarefas suportadas.

## Testes

```bash
swift test                 # core compacto
cd MLX && swift test       # rede e pipeline MLX
```

## Integridade do payload

`MANIFEST.sha256` cobre os arquivos versionados deste diretório, exceto o próprio manifesto. Confira com
`shasum -a 256 -c MANIFEST.sha256` e regenere-o ao alterar o payload.

A referência histórica é `ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev`, commit
`b9e0de67059799e93e63a9f09bbfd99a300312d9`. Preserve `LICENSE` e `NOTICE`.
