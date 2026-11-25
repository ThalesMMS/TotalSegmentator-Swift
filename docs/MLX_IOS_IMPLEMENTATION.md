# TotalSegmentator nativo no iPad

Implementação experimental do roadmap [#1](https://github.com/ThalesMMS/TotalSegmentator-Swift/issues/1).
O marco é **`total`, perfil `fast`, Dataset297, fold 0, 3 mm, sem TTA**: 117 estruturas e fundo. O `total`
standard de 1,5 mm em cinco partes e a seleção de estruturas (`roiSubset`) também rodam pelo orquestrador de preset.

O aparelho físico de referência é o **iPhone 13 Pro Max** desde 25/11/2026; as evidências atuais estão em
[IPHONE_VALIDATION.md](IPHONE_VALIDATION.md). As seções abaixo sobre o iPad Pro M4 são o histórico das medições
anteriores.

## Código e execução

- `Sources/TotalSegmentatorCore/Compact*.swift`: intensidades Float32, geometria Double, rótulos UInt8/UInt16 e pré/pós-processamento.
- `MLX/Sources/TotalSegmentatorMLX`: rede PlainConvUNet, pesos, operadores GPU, cache e cancelamento.
- `MLX/Sources/TotalSegmentatorMLXPipeline`: execução por volume e instalação local dos modelos.
- `BenchmarkApp`: aplicativo Release de medição no iPad físico.
- A integração do viewer fica na cópia local irmã `Isis-DICOM-Viewer-TotalSegmentator-Swift`,
  em `Packages/Sources/ViewerUI/NativeSegmentation`. O projeto original `Isis-DICOM-Viewer` é preservado.
  O [patch reproduzível](../integration/README.md) inclui a integração e verifica cada arquivo por hash.
  A [matriz de entrega](MLX_DELIVERY_MATRIX.md) distingue suporte declarado e gates medidos.

O runtime não interpreta Python, não executa subprocessos nem acessa um serviço de inferência.
O aplicativo e a pipeline usam Swift; MLX usa suas bibliotecas nativas C++ e Metal.
Python é usado somente no Mac para converter pesos e produzir/comparar referências.

Prepare os bundles conforme [MLX_MODEL_CONVERSION.md](MLX_MODEL_CONVERSION.md).
O aplicativo permite importar a pasta pelo Files. A instalação copia os arquivos em blocos,
verifica pesos, planos, rótulos, proveniência e licença e só então publica o diretório verificado.
Uma importação inválida preserva as instalações anteriores. Os modelos podem ser selecionados
e removidos pelo menu do botão TotalSegmentator; o último modelo selecionado é restaurado.

O MLX exige GPU Apple Silicon física. O simulador pode testar a interface e fixtures técnicas,
mas recusa a inferência MLX. O core CPU continua independente do pacote MLX.

## Rede genérica e ensemble de folds (#2755)

**Rede.** `PlainConvUNet` roda qualquer rede descrita pelo manifesto v2:

- número de estágios;
- kernels e strides por eixo, com padding `(k-1)/2` por eixo;
- canais de saída arbitrários;
- convolução transposta com o stride do estágio (`strideTranspose`: kernel igual ao stride, uma GEMM
  por fase espacial e intercalação dos eixos).

Um patch precisa ser múltiplo da redução total de cada eixo (`MLXModelManifest.downsampling`, por
exemplo 16 × 32 × 32 no Dataset552), e não mais de 16. Os kernels de InstanceNorm/LeakyReLU e a janela
de escores na GPU já não dependiam do número de canais nem de patch cúbico.

**Ensemble.** A sessão carrega uma rede por fold do bundle.

- `predict` e `predictChunks` devolvem a média dos logits dos folds em Float32.
- No volume, cada fold soma à janela de escores seus logits ponderados por `importância / N`, com os
  pesos da janela somados uma vez por patch.
- Com um fold, nada muda: o fator não é aplicado.
- Todos os folds ficam carregados juntos. A admissão de memória conta o dobro dos arquivos de pesos
  de todos os folds, porque a carga mantém o arquivo decodificado e a cópia convertida (antes era uma
  constante de 64 MiB).
- **Tolerância em relação ao nnU-Net:** o nnU-Net acumula a janela de cada fold e só então tira a
  média. Aqui as parcelas de cada fold entram na mesma janela, que arredonda para Float16 a cada soma
  quando o acumulador de referência está ativo. O resultado difere do nnU-Net só pelo arredondamento
  Float16 dessas somas parciais. No patch, sem janela, a média é a mesma do nnU-Net dentro da
  tolerância abaixo.

**Validação** (Mac M4 Pro, precisão FP32, bundles FP32, patch inteiro de treino, CT público do
upstream; relatórios em `../validation/mlx/network/`). A tolerância é a do 297:
`|Δ| ≤ 1e-4 + 1e-3·|referência|` por logit. A referência PyTorch vem de `tools/mlx_patch_reference.py`,
e o fixture de dois folds de `tools/mlx_ensemble_fixture.py`, com o segundo fold igual ao primeiro com
ruído gaussiano de 5 % do desvio de cada tensor.

| Bundle | Forma | Patch | Máx. \|Δ\| | Logits fora da tolerância | Rótulos divergentes |
| --- | --- | --- | ---: | ---: | ---: |
| 297 | 5 estágios, 118 canais | 112 × 112 × 128 | 1,0e-4 | 0 | 0 |
| 298 | 5 estágios, 118 canais | 64³ | 2,4e-4 | 0 | 0 |
| 315 | 6 estágios, 4 canais | 128³ | 7,7e-5 | 0 | 0 |
| 552 | 6 estágios, kernel `[1,3,3]`, stride `[1,2,2]`, 13 canais | 64 × 192 × 160 | 1,6e-4 | 0 | 0 |
| 775 | 6 estágios, stride `[1,2,2]` no último, 20 canais | 80 × 160 × 160 | 2,6e-4 | 24 de 41 milhões | 0 |
| 297, ensemble de 2 folds | média de dois folds | 112 × 112 × 128 | 7,3e-5 | 0 | 0 |

- **775:** os 24 logits fora da tolerância estão perto de zero, onde a parte relativa da tolerância
  some, e o argmax é idêntico em todos os voxels.
- **`--verify-chunks`:** todos os bundles devolvem grupos de canais idênticos à saída inteira.
- **Rótulos do `total fast`:** o validador de volume produz os mesmos SHA-256 de antes nos quatro
  volumes de referência (tabela em `Docs/NativeTotalSegmentator.md`).
- **Ensemble com dois folds idênticos:** reproduz exatamente os rótulos do modelo único no `example_ct`.
- **Testes de GPU:** `xcodebuild test -scheme TotalSegmentatorMLX-Package` com
  `TEST_RUNNER_TS_MLX_BUNDLE` apontando para o bundle incluído roda os 29 testes, entre eles
  `ChunkedInferenceTests`, `GPUScoreWindowTests` e os testes de operadores. Todos passaram, sem pulos.

## Pré-processamento e restauração genéricos (#2756)

`CompactPreprocessing.prepare` segue o `DefaultPreprocessor` do nnU-Net para qualquer plano 3D de um canal
aceito pelo manifesto v2, depois da reamostragem externa do TotalSegmentator quando o bundle tem `resample`:

1. **Espaçamento externo** em XYZ canônico, anisotrópico ou não (o `plans.json` guarda o do plano em ZYX).
   Com `resample: null`, o nnU-Net recebe a imagem canônica sem cast Int32.
2. **Crop para o não-zero**, pela caixa da máscara com buracos preenchidos.
3. **Normalização** do plano (`CompactNormalization`):
   - `CTNormalization` com as estatísticas do plano; `use_mask_for_norm` não se aplica, como no upstream;
   - `ZScoreNormalization` sem máscara, sobre o crop;
   - `ZScoreNormalization` com máscara: `binary_fill_holes` dos voxels não nulos, fundo 6-conexo.
   A média e o desvio repetem o NumPy em Float32: soma em pares (`pairwise_sum`), e, numa view não
   contígua, grupos de linhas inteiras de até 8192 valores, sem atravessar o plano. O quociente
   é feito em Float64.
4. **Grade do plano:** `compute_new_shape` com o espaçamento Float32 que o nnU-Net lê do cabeçalho NIfTI.
   Se a forma muda, os dados passam pela spline de ordem 3 do skimage/SciPy (`CompactResampling`):
   pré-filtro com 12 amostras de borda, recorte à faixa de entrada e eixo separado de ordem 0 acima
   do limiar de anisotropia.
5. **Transposição do plano:** a entrada da rede fica na ordem de eixos do plano.
   A restauração volta pelos strides dessa ordem.

**Restauração.** Sem reamostragem interna, a janela na GPU devolve o argmax, como antes. Com
reamostragem interna, `segmentScores` devolve os escores normalizados de todos os voxels, arredondados
como o acumulador. `CompactResampling.labels` refaz, voxel a voxel, a reamostragem de logits do nnU-Net:

- ordem 1, ou 0 no eixo separado;
- produto dos pesos na ordem do SciPy;
- recorte do skimage;
- arredondamento Float16.

Depois tira o argmax (primeiro máximo), sem guardar nenhum canal reamostrado. Crop, zoom externo e
orientação são desfeitos como antes.

**Memória.** `estimatedAdmissionBytes` não conhece a orientação da série antes da preparação. Por isso
usa a atribuição de eixos mais cara entre as seis possíveis, para os espaçamentos externo e do plano.
Quando o plano reamostra, `MLXMemoryBudget` conta também os escores no host (Float32 por canal)
e os rótulos do crop.

**Validação** (Mac M4 Pro, `tools/mlx_preprocessing_reference.py --plan-cases` contra o
`DefaultPreprocessor.run_case_npy` e o `convert_predicted_logits_to_segmentation_with_correct_shape` do
nnU-Net 2.6.2, NumPy 2.4.2; registro em `../validation/mlx/preprocessing/2756-plan-cases.json`).
Os planos 775, 552 e 315 são os dos bundles. Os de ZScore e transposição editam o plano do 315. Os logits
são campos sintéticos em Float16.

| Caso | Plano | Entrada | Voxels | Entrada divergente | Máx. \|Δ\| | Rótulos divergentes |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `anisotropic-775` | externo `[0,75, 0,75, 1]` | aorta, LPS 1,5 mm | 44,5 M | 0 | 0 | — |
| `anisotropic-552` | externo `[0,4385, 0,4346, 1]` | pulmonar, LPS 1,5 mm | 24,7 M | 0 | 0 | — |
| `null-315` | `resample: null`, 1,5 mm | `example_ct` 3 mm | 11,0 M | 1 | 2,4e-7 | 0 de 1,38 M |
| `null-315-thick-slices` | idem, eixo Z separado | `example_ct_sm` como 0,8 × 0,8 × 3 mm | 0,21 M | 0 | 0 | 0 |
| `mr-zscore` | ZScore sem máscara, externo 1,5 mm | `example_mr_sm` | 1,70 M | 0 | 0 | — |
| `mr-zscore-mask-null` | ZScore com máscara, `null` | `example_mr_sm` | 1,69 M | 0 | 0 | 0 |
| `transpose-null` | `transpose_forward [2,0,1]`, `null` | `example_ct_sm` | 1,11 M | 0 | 0 | 0 |

- **Tolerância:** sem reamostragem interna, a entrada é idêntica bit a bit. Com ela, a spline é avaliada
  eixo a eixo, e não em produto tensorial como no SciPy, e a diferença fica no arredondamento (≤ 1e-6).
- **Limite conhecido:** com transposição e ZScore juntos, a ordem da soma do NumPy segue a view
  transposta, o que não é reproduzido. Nenhum plano do catálogo baixado transpõe.
- **Ponta a ponta com `resample: null`:** `ts-mlx-volume-validate` com o bundle 315 no `example_ct_sm`
  (3 mm, grade do plano 1,5 mm) foi comparado com a rede oficial pelo `nnUNetPredictor` em CPU.
  O bundle FP32 dá rótulos idênticos nos 369.660 voxels; o FP16 difere em 7.
- **Rótulos do `total fast`:** o validador de volume produz os mesmos SHA-256 nos quatro volumes de
  referência.

## Orquestrador de preset e recorte (#2757)

`MLXPresetPipeline` roda uma tarefa do catálogo, e não mais só um bundle:

1. **Modelo de recorte.** Se a tarefa recorta, o modelo de recorte do catálogo roda no volume inteiro:
   - o Dataset297 incluído (`total fast`, o modo `--robust_crop` do upstream) nas tarefas CT;
   - o 852 nas MR;
   - o 300 no `body`.
   O resultado já vem restaurado na grade original.
2. **Caixa** (`CompactCrop.around`): a caixa da união dos rótulos listados em `crop.labels`, crescida pela
   margem efetiva do catálogo (20 mm; 10 mm no `teeth`). Segue `get_bbox_from_mask`:
   - a margem em voxels é `int(mm / espaçamento)`, com o espaçamento Float32 que o nibabel grava para a affine;
   - o limite superior é exclusivo;
   - a caixa é limitada à imagem, nos índices do volume original, antes da reorientação canônica.
3. **Recorte** (`ScalarVolumeView.cropped`): uma view sobre os mesmos pixels, sem cópia, com a origem da
   affine deslocada. Os valores passam por `astype(np.int32)`, truncados, como o upstream grava o recorte.
   As tabelas diretas de leitura levam esse cast até a reamostragem.
4. **Modelo da tarefa** no recorte. `LabelVolume.uncropped` cola o resultado num volume de zeros com a
   forma original (`undo_crop`).
5. **Máscara vazia:** o resultado é `.regionNotFound`, e o modelo da tarefa não roda. No viewer isso vira
   o desfecho "Região não encontrada", sem série SEG.

**Execução.**
- Um preset por vez: o ator recusa uma segunda execução, como o `MLXVolumePipeline`.
- Cada modelo passa pela admissão de memória do `MLXVolumePipeline`, carrega os pesos, roda e os descarrega
  antes do próximo.
- O cancelamento é verificado entre blocos (no pipeline de volume) e entre os modelos.
- O painel mostra a etapa de cada modelo, por exemplo "Localizando a região (total) · bloco 3 de 10" e
  "Segmentando <tarefa>". Os blocos são contados por modelo, e cada modelo ocupa uma parte igual da barra.
- `ts-mlx-volume-validate` roda o preset com `--task`, `--profile` e `--crop-bundle`.
- Recortar pelo resultado de outra tarefa (`teeth`) e as tarefas em partes ficam para a #2759.

**Validação** (Mac M4 Pro; registro em `../validation/mlx/preset/2757-pleural-pericard-effusion.json`).
`tools/mlx_preset_reference.py` roda o `nnUNet_predict_image` do checkout fixado duas vezes, como o
`python_api` com `--robust_crop`: o 297 no volume inteiro e o 315 no recorte. É CPU, sem TTA e sem o
envio de estatísticas de uso do `python_api`. A comparação usou `pleural_pericard_effusion` no
`example_ct` público:

- **Caixa:** x 4–112, y 11–84, z 95–112. É idêntica à do upstream, tanto pela máscara do 297 do upstream
  quanto pela do 297 do Isis (passo 0,5) no mesmo volume.
- **Rótulos:** o 315 FP32 concorda com o upstream em 100 % dos voxels. O FP16 concorda em 99,99986 %,
  com Dice 0,9997 na estrutura com pelo menos 100 voxels e nenhuma estrutura ausente.
- **Tempo:** 3,7 s e 2,8 s para os dois modelos.
- **Testes do orquestrador** (`MLXPresetPipelineTests`, modelos sintéticos sem pesos):
  - caixa crescida e colagem de volta;
  - máscara vazia;
  - cancelamento durante o modelo de recorte e entre os modelos;
  - falta de memória antes do segundo modelo;
  - tarefa sem recorte;
  - recusa de tarefas em partes.
- **`total fast` pelo orquestrador:** o mesmo SHA-256 de rótulos no `example_ct`.

## Reuso do `total fast` salvo como recorte (#2758)

Um SEG `total fast` já salvo da série substitui o modelo de recorte quando é exatamente o que ele
calcularia. Os critérios estão em `NativeSegmentationCropReuse`, no viewer:

- Label map TotalSegmentator sem edição: `TOTALSEG`, sem derivação, todos os segmentos `AUTOMATIC` com a
  mesma Algorithm Identification.
- Mesma tarefa, perfil e dataset do modelo de recorte (`total fast Dataset297 <dtype>`).
- Mesmo SHA-256 dos pesos, agora gravado completo nos parâmetros.
- Bloco igual ao treinado. Um SEG feito com `96³` ou `80³` não serve.
- Cada frame sobre uma fatia da série, pela instância de origem e pela geometria do plano.

O SEG aceito vira um `LabelVolume` na grade original e entra no `MLXPresetPipeline` como
`MLXReusedRegion`. O 297 não é carregado. Sem SEG válido, o 297 roda como na #2757, sem erro.

**Registro.**
- O andamento mostra "Segmentando <tarefa>, região do resultado total fast salvo".
- O relatório de execução registra o SEG usado.
- A Algorithm Identification do SEG da tarefa leva `crop=SEG <SOP Instance UID>` ou `crop=total fast run`.
- `ts-mlx-volume-validate --crop-labels` faz o mesmo com um arquivo de rótulos.

**Validação** (`../validation/mlx/preset/2758-saved-region.json`): `pleural_pericard_effusion` (315
FP16) no `example_ct`. Com os rótulos salvos do `total fast`, o resultado tem o mesmo SHA-256 da execução
que roda o 297 (`b242965e…`), com a mesma caixa. Só os pesos do 315 foram carregados (2,3 s contra 2,8 s).
`NativeSegmentationCropReuseTests` cobre o SEG aceito, a reconstrução na grade e cada motivo de recusa:

- pesos;
- bloco reduzido;
- outro modelo;
- SEG binário;
- SEG derivado;
- sem identificação;
- instância de outra série;
- plano deslocado.

## Tarefas em partes e em dois estágios (#2759)

**Partes.** `total` standard (291–295), `total_mr` standard (850–851) e `headneck_muscles` (778–779) rodam
cada parte na mesma entrada (recortada, quando a tarefa recorta) e combinam o resultado com
`CompactPartCombination`, na ordem do catálogo:

- os rótulos locais de cada parte viram os rótulos finais pelo mapa da parte;
- os voxels não nulos de uma parte posterior sobrescrevem as anteriores;
- um rótulo local sem rótulo final é descartado.

É a tabela do `nnunet.py` com `np.copyto(..., where=mapped != 0)`. Como no upstream, a combinação é feita na
grade de trabalho do modelo, onde o pós-processamento (#2760) roda antes da única restauração para a grade
original. Só o volume combinado fica na memória, e o passo de janela de cada parte vem do seu bundle, conferido
com o catálogo (0,8 no `total`/`total_mr` standard).

**Dois estágios.** Quando o recorte vem de outra tarefa (`teeth`, pelo `craniofacial_structures`), o
primeiro estágio é o preset inteiro dessa tarefa, com o próprio recorte pelo `total fast`. O resultado dele,
na grade original, dá a caixa de `teeth_lower`/`teeth_upper` com 10 mm. O andamento conta os modelos de
todos os estágios. O refinamento do `vertebrae_pp_refined` combina dois resultados no pós-processamento e
fica com a #2760.

**Divisão em z.** O upstream divide em três blocos em z uma tarefa em partes cuja grade reamostrada passa de
512 × 512 × 900 voxels. O Isis não divide, porque a janela de escores na GPU já limita a memória por plano.
O limiar não é alcançado na prática:
- o MELANIX de corpo inteiro (512 × 512 × 1203, 0,98 × 0,98 × 1,5 mm) dá 334 × 334 × 1203 ≈ 134 M voxels a
  1,5 mm;
- os pescoços recortados do `headneck_muscles`, a 0,75 mm, ficam bem abaixo disso.

**Validação** (Mac M4 Pro, `tools/mlx_preset_reference.py` contra o `nnUNet_predict_image` do upstream, sem
TTA; registro em `../validation/mlx/preset/2759-parts-and-stages.json`). O `total` rodou em CPU. Os modelos de
0,5 e 0,75 mm rodaram com `--device mps`: esta build do PyTorch não tem oneDNN, e a convolução 3D em CPU
desdobra cada bloco e passa dos 24 GB da máquina.

| Tarefa | Volume | Isis FP32 | Isis FP16 | Tempo Isis FP32/FP16 | Upstream |
| --- | --- | --- | --- | --- | --- |
| `total` standard (5 partes) | `example_ct` público | concordância 100 % | 99,995 %, Dice mín. 0,997 | 34 s / 29 s; pico 3,4 / 2,0 GB | CPU 20 min; pico 22,8 GB |
| `teeth` (2 estágios) | crânio Manix, 512 × 512 × 460 | 100 % na mesma região | 99,99996 %, Dice mín. 0,996 | 133 s / 103 s; pico MLX 1,9 / 1,1 GB | MPS 247 s; pico 15 GB |
| `headneck_muscles` (2 partes) | MELANIX, pescoço recortado | 100 % na mesma região | 99,99999 %, Dice mín. 0,9996 | 77 s / 70 s; pico MLX 2,7 / 1,5 GB | MPS |

"Na mesma região" é o estágio da tarefa sobre a caixa da região do Isis (`--crop-by-isis-region`). Com a
região do próprio upstream, a caixa muda um pouco:

- **`teeth`:** na recursão, sem `--robust_crop`, o upstream recorta o `craniofacial_structures` pelo 298. O
  Isis usa o 297, como faz com `--robust_crop`. Com o 297 dos dois lados, o `craniofacial_structures`
  concorda em 99,999997 % (Dice mín. 0,9999999). Pelo 298, a caixa do `teeth` termina um voxel acima em x e
  z. A maxila (250 voxels, cortada pela borda da caixa nas fatias 221–222) só existe na caixa do upstream.
  Assim, a concordância é 99,998 %, com essa estrutura ausente no Isis.
- **`headneck_muscles`:** o `total fast` do PyTorch no MPS e o do MLX diferem nas clavículas. O limite
  superior em x é 398 no upstream e 395 no Isis, e a concordância fica em 99,998 % (Dice mín. 0,952).

- `CompactPartCombinationTests` cobrem sobrescrita, mapa de rótulos, rótulo sem mapa e armazenamento de 16 bits.
- `MLXPresetPipelineTests` cobrem as cinco partes do `total` com sobrescrita e rótulo descartado, e o `teeth`
  em dois estágios.
- `total fast` continua com os mesmos SHA-256 de rótulos nos quatro volumes de referência.
- A medição no iPhone físico precisa dos bundles de partes instalados no app, o que depende da biblioteca de
  modelos por tarefa (#2763). Fica com a #2761.

## Seleção de estruturas (`roiSubset`, #18)

`MLXPresetPipeline.run(…, roiSubset:)` reproduz o `--roi_subset` do upstream para `total` e `total_mr`:

1. O modelo `fast` da tarefa (Dataset297 ou 852, o 3 mm do `--robust_crop`) roda no volume inteiro, ou um
   resultado salvo dele é reutilizado. A caixa é a união das estruturas pedidas, crescida 20 mm.
2. Só as partes cujo mapa de rótulos contém uma estrutura pedida rodam, na ordem e com a precedência do catálogo.
3. O resultado mantém só as estruturas pedidas (`LabelVolume.keeping(names:)`).

Estruturas fora da tarefa e tarefas que já recortam são recusadas. A estimativa de admissão e a contagem de
modelos seguem a mesma seleção. `ts-mlx-volume-validate --roi-subset` e `tools/mlx_preset_reference.py
--roi-subset` fazem a comparação: no `example_ct`, com `kidney_left,kidney_right,liver,sacrum,spleen`, rodaram o 297,
o 291 e o 292 (3 dos 7 modelos), a caixa foi a do upstream, o FP32 ficou idêntico em todos os voxels e o FP16 em
99,99964% (Dice mín. 0,99983). Registro: `../validation/mlx/preset/roi-subset-total-standard.json`.

## Pós-processamento por tarefa (#2760)

O `nnUNet_predict_image` aplica as regras da tarefa depois de combinar as partes, na grade reamostrada e
canônica do modelo, antes de voltar à grade original. O Isis faz o mesmo:

1. O `MLXVolumePipeline.runOnWorkingGrid` devolve os rótulos na grade de trabalho inteira
   (`CompactWorkingLabels`), com fundo fora do recorte do nnU-Net.
2. As partes se combinam nessa grade.
3. `CompactPostprocessing` aplica as regras do catálogo, na ordem do `nnunet.py`:
   - rótulos auxiliares (`kidney_cysts` 3 e 4);
   - maior componente de `body_trunc` e remoção dos componentes de `body_extremities` até 50.000 mm³;
   - `vertebrae_pp`: se rótulos diferentes se tocam, componentes de pelo menos 100 mm³ reetiquetados pelo
     centróide em z; depois, dilatação elipsoidal de 3 mm só sobre o fundo;
   - `--remove_small_blobs` opcional, 200 mm³ em todos os rótulos.
4. Uma única restauração leva o resultado à grade original, e depois vem o uncrop.
5. O `vertebrae_pp_refined` roda o 305 no volume inteiro. As vértebras são dilatadas 2 mm pelos zooms
   originais e ficam só onde o 305 marca corpo vertebral (1).

Os detalhes que mudam voxels seguem o Python fixado:
- componentes com conectividade 6, numerados como o `ndimage.label`, que decide empates (o primeiro maior
  componente, centróides iguais);
- volumes em mm³ calculados em Float32, como os zooms do NIfTI;
- o elemento elipsoidal do `np.ogrid[-r:r+1]`, que não é centrado quando `r` não é inteiro e fica vazio a 6 mm.

`skin` não entra: é uma saída por estrutura do upstream, e o Isis grava um único label map.
`oculomotor_muscles` rótulo 1 (`skull`) e `lung_nodules` rótulo 1 (`lung`) continuam no resultado, como
no upstream.

**Validação** (registros em `../validation/mlx/postprocessing/`):

- `tools/mlx_postprocessing_reference.py` roda as funções do `postprocessing.py` fixado, chamadas como o
  `nnunet.py` as chama, em 10 volumes sintéticos:
  - auxiliares, com e sem remoção de fragmentos;
  - `body` com empate e fragmentos em torno do limiar;
  - `vertebrae_pp` separado, anisotrópico, contado de baixo, contado de cima e com centróides iguais;
  - refinamento pelo 305.

  Também gera 12 elementos elipsoidais. `CompactPostprocessingReferenceTests` reproduz todos, voxel a voxel.
- `MLXPresetPipelineTests` cobrem as regras de `body` na grade de trabalho, a opção de 200 mm³ e o
  `vertebrae_pp_refined` com o 305 no volume inteiro.
- Tarefas completas contra o upstream (`--device mps`):

  | Tarefa | Volume | Isis FP32 | Isis FP16 | Tempo Isis FP32/FP16 |
  | --- | --- | --- | --- | --- |
  | `kidney_cysts` | `example_ct` | 100 % | 100 % | 7,0 / 5,8 s |
  | `body` | `example_ct` | 100 % | 99,9997 %, Dice mín. 0,99999 | 12,2 / 9,9 s |
  | `vertebrae_pp` | `example_ct` | 100 % | 99,99993 %, Dice mín. 0,9996 | 12,8 / 10,6 s |
  | `body` | MELANIX, corpo inteiro | 100 % | 99,99985 %, Dice mín. 0,99999 | 205 / 168 s |
  | `vertebrae_pp` | MELANIX, 24 vértebras | 100 % | 99,99999 %, Dice mín. 0,9998 | 223 / 187 s |

  O `example_ct` não tem cistos: nos dois lados só restam os rins auxiliares removidos, e o resultado é vazio.
  No MELANIX o upstream levou 453 s e 601 s no MPS, com pico de 15,9 e 26,8 GB. O Isis teve pico de 7,2 e
  7,7 GB, incluindo o NIfTI Float64 do validador. Registro em `../validation/mlx/postprocessing/2760-tasks.json`.
- `total fast` mantém os mesmos SHA-256 de rótulos nos quatro volumes de referência.

## Pipeline e memória

1. O Isis entrega uma view somente de leitura sobre seus pixels originais decodificados pelo GDCM,
   com slope/intercept por frame. Não é criada uma cópia integral Double do exame.
2. A view reorganiza eixos e sinais sem copiar o volume. A reamostragem externa de 3 mm segue
   a ordem das operações do SciPy em Double, inclusive o cast Int32 quando há mudança de spacing.
   Somente o resultado compacto e a normalização são armazenados em Float32.
3. A rede recebe um patch `[112,112,128]` DHW por vez, recortado na GPU do volume normalizado
   já preenchido. O bundle selecionado define a precisão das convoluções. Estatísticas de
   InstanceNorm continuam Float32, calculadas em kernels Metal (`InstanceNormKernels`) sem
   cópias Float32 do tensor inteiro.
4. A saída permanece na GPU. Cada grupo de canais é somado a uma janela de escores com a
   profundidade de um patch em Z e todos os canais (`MLXScoreWindow`). Os slots em Z são
   circulares: planos que nenhum patch posterior alcança viram rótulos e liberam o slot.
   Não há arquivo de escores nem cópia CPU dos logits.
5. A política padrão reproduz os arredondamentos Float16 do acumulador oficial: atualização dos
   escores, soma dos pesos e divisão final. A política Float32 continua disponível para
   experimentos. O acumulador em disco do core (`CompactSlidingWindow`) permanece como
   referência CPU; `GPUScoreWindowTests` exige rótulos idênticos entre os dois.
6. O argmax usa o primeiro canal com o maior escore normalizado. Para o Dataset297, a grade
   interna já é 3 mm e a restauração interna dos logits é identidade. A máscara externa é
   restaurada por vizinho mais próximo na geometria original. Planos não suportados são recusados.
7. O viewer guarda um labelmap inteiro compacto e materializa máscaras apenas para o corte
   visível e os segmentos habilitados. Não guarda uma máscara binária por órgão e por volume.

Para um exame de 512 × 512 × 461, um labelmap UInt8 tem payload de 115,25 MiB.
Esse número não é o footprint do aplicativo. A telemetria mede o processo completo; alocações
Metal já estão incluídas nele e não devem ser somadas novamente.

O [inventário de buffers](../validation/mlx/volumes/buffer-inventory.json) registra tamanhos
calculados a partir do código anterior, com acumulador em disco, e das dimensões validadas do CT-461-A. A entrada normalizada
ocupa cerca de 13,27 MiB, o chunk de quatro canais 24,5 MiB, e os escores em disco cerca de
815 MiB. O scratch de uma banda Float32 é limitado a 16 MiB, com até 8 MiB adicionais
durante conversão Float16. Esses números descrevem buffers com durações distintas;
não substituem um trace de alocações ou a medição do pico do processo.

Uma sessão por processo protege a carga do modelo durante toda a execução do volume.
Cancelamento, mudança de série, saída da tela e passagem ao background descartam o resultado
pendente; um comando Metal já submetido termina antes da liberação. Avisos de memória não
cancelam. No iPhone e no iPad, só o estado térmico `critical` impede novas execuções e cancela
a execução corrente. Uma instalação de modelo pode terminar depois de sair da tela,
mas sua intenção de executar automaticamente é invalidada ao sair, trocar de série
ou perder a cena ativa. O modelo instalado continua disponível para a próxima execução.
A política `process-limit-v4` (Isis #2761) estima a preparação do volume, a janela de escores, a
imagem na GPU, os rótulos, o pico da rede por voxel de patch conforme a largura do encoder
(`encoderChannelsPerVoxel`) e uma parcela do processo fora da contagem do MLX. Compara com
`os_proc_available_memory()` mais uma reserva de 256 MiB antes de preparar o volume, antes de
carregar os pesos e antes de cada patch. Um preset soma, modelo a modelo, o que a execução retém
entre eles (`MLXPresetPipeline.estimatedAdmissionBytes`). Não há teto fixo; o limite é o do
processo no aparelho, elevado pelo entitlement `increased-memory-limit` do app. Esse orçamento
é conservador para os perfis medidos, não uma garantia para qualquer exame. As seções de
evidência abaixo descrevem executáveis anteriores, com acumulador em disco.

## Evidência obtida

Os relatórios de [volumes](../validation/mlx/volumes/summary.csv) registram versões, pesos,
precisão, geometria, Dice, presença, volumes por estrutura e distâncias de superfície.
Os três arquivos públicos não estabelecem três pacientes independentes nem validação clínica.

| Comparação com a referência oficial | example_ct | aorta | pulmonary |
| --- | ---: | ---: | ---: |
| Voxels diferentes, rede Float32 | 0 | 8 | 0 |
| Concordância, rede Float16 mista | 99,9793% | 99,9797% | 99,9604% |

Ambos os modos passaram seus limites publicados, com a geometria original preservada e sem
desaparecimento de estruturas. O pré-processamento dos três casos e o mapa gaussiano nominal
foram idênticos, elemento por elemento, aos arquivos de referência.

No CT-461-A, com oito patches sobrepostos, o volume completo no Mac também passou:
FP32 produziu zero diferenças em 120.848.384 voxels; FP16 teve concordância de
99,9849% e Dice mínimo elegível de 0,99510. A geometria foi preservada e nenhuma
estrutura desapareceu. Os tempos de pipeline foram 43,22 s e 36,19 s, respectivamente.
Esses tempos excluem a leitura NIfTI do validador e não representam desempenho no iPad.

A política inicial de acumulação Float32 falhou no limite de Dice de uma estrutura pequena
do caso pulmonary. A reprodução dos arredondamentos oficiais corrigiu essa diferença;
os relatórios negativos permanecem em `.mlx-validation/volumes` e o limiar não foi alterado.

No iPad Pro M4 físico, o patch nominal Float32 passou todos os 189.464.576 logits da tolerância
`1e-4 + 1e-3 × abs(referência)`, com rótulos idênticos. A precisão mista alterou 451 dos
1.605.632 rótulos nesse patch e não satisfaz a tolerância de logits Float32, como registrado.
Em 20 forwards por precisão, os picos de processo foram 2,493 GiB em FP32 e
1,808 GiB em FP16, sem crescimento contínuo entre as execuções. Após descarregar,
memória ativa e cache MLX voltaram a zero. Um trace separado registrou 304 intervalos
GPU e zero erros de command buffer. São medições do host de inferência, não do Isis
com o exame aberto.

A convolução transposta original do MLX apresentou resultados não determinísticos no patch
nominal. A implementação atual usa multiplicação de matrizes com oito fases e reorganização
dos eixos, válida para kernel 2/stride 2 sem sobreposição. O caso nominal permanece como regressão.

Validação local: 865 regressões CPU, 16 testes da pipeline compacta e nove testes de
manifesto/instalação passaram. O build completo Release iOS do Isis passou e os
quatorze testes Mac focados em segmentação/overlay/admissão/políticas de lifecycle e 21 de licenças/proveniência
passaram sem falhas ou skips. O lint completo do fork passou. [MLX/VALIDATION.md](../MLX/VALIDATION.md) documenta também
chunks, cancelamento, liberação de cache e os 11 logits fora da tolerância no diagnóstico 32³.

## Volumes completos no iPad

O Isis Release processou CT-461-A com o bundle FP16 instalado pelo store local.
A entrada normalizada exportada contém 3.479.670 Float32 idênticos à referência,
inclusive a aplicação dos intercepts diferentes por frame. A máscara de
120.848.384 bytes foi idêntica à saída Mac FP16. Contra PyTorch FP32, a concordância
foi 99,9849%, o Dice mínimo elegível 0,99510 e nenhuma estrutura desapareceu.
Shape e affine foram verificados na grade original. O FP32 físico também passou
com zero diferenças contra PyTorch e contra o Mac FP32.

| Medição da primeira rodada física | Resultado | Meta |
| --- | ---: | ---: |
| Pipeline até o resultado no viewer | 17,562 s | ≤180 s |
| Pico de processo | 2,2105 GiB | ≤3 GiB |
| Incremento sobre a amostra anterior à chamada | cerca de 1,843 GiB | ≤2 GiB |
| Maior intervalo observado do sampler | 50,97 ms | ≤100 ms |

O processo inteiro durou 30,949 s, incluindo importação, esperas do protocolo e
descarte. A bateria estava carregando, com thermal state nominal. O pico da fase
exame aberto foi cerca de 514,4 MiB, mas a última amostra antes da chamada já
havia retornado a cerca de 376,5 MiB. O incremento usa essa baseline imediata,
mais conservadora do que subtrair o pico transitório de abertura. Essas medidas pertencem à primeira rodada. Três processos separados e um processo
com primeira chamada mais dez repetições concluíram sem falhas de inferência.
A mediana das dez chamadas aquecidas foi 15,326 s. A auditoria do CSV encontrou
dois gaps de 817 e 462 ms, acima do gate de 100 ms, por isso essa rodada não
aprova a amostragem de memória. O coletor foi corrigido para separar
a captura da escrita em disco e contar falhas de escrita. O protocolo final abaixo
foi executado novamente com o binário corrigido.

Usando a mediana do segundo anterior a cada chamada, o maior incremento FP16
observado foi 1.940,3 MiB, cerca de 1,895 GiB. FP32 atingiu pico total de 2,8798 GiB
e incremento de 2.573 MiB: passa o teto total, mas falha a meta incremental de
2 GiB. A versão 2 da admissão usa estimativas conservadoras de 2.200 MiB para
FP16 e 2.850 MiB para FP32, mantendo teto total de 3 GiB e reserva dinâmica de
256 MiB. O perfil FP32 pode ser recusado nesse exame pela margem prevista.
Na execução física final, FP32 foi recusado antes da inferência por esse orçamento,
com pico de 555,38 MiB. A recusa é o resultado esperado da proteção, não uma
segmentação concluída. Os testes de interação e de lifecycle têm aceite separado.

O [protocolo final](../validation/mlx/ipad-final-protocol.json) usa o mesmo executável
Release em quatro processos, sem profiler nem captura de tela durante a medição:

| Medição final FP16 | Resultado | Meta |
| --- | ---: | ---: |
| Três chamadas frias | 15,604 / 15,419 / 15,322 s | ≤180 s por chamada |
| Dez chamadas aquecidas, mediana / máximo | 15,160 / 15,331 s | ≤180 s por chamada |
| Maior pico entre os quatro processos | 2,2725 GiB | ≤3 GiB |
| Maior incremento sobre a amostra anterior à chamada | 1.885,45 MiB | ≤2.048 MiB |
| Maior intervalo do sampler | 54,25 ms | ≤100 ms |
| Falhas de leitura / escrita das amostras | 0 / 0 | 0 |

Os tempos terminam na publicação do labelmap no estado do viewer; o instante de
apresentação do primeiro frame com overlay não foi medido. As medidas acima
pertencem ao executável `d57e27b9…5bc0`. O ajuste posterior de política térmica e
autorun após importação tem build e smoke separados; não transfere automaticamente
esse protocolo completo ao novo binário.

O processo aquecido inclui uma chamada inicial e dez repetições. Depois de todas
as chamadas, os bytes ativos e de cache MLX voltaram a zero; o estado térmico
permaneceu nominal. O footprint após descarte, medido pela mediana do último
segundo dessa fase, caiu de 602,627 MiB após a chamada inicial para 582,893 MiB
após a décima repetição. A variação de −19,734 MiB atende o limite residual de
64 MiB nesse protocolo. A baseline já inclui o volume que o Isis mantém em cache.

Os quatro processos finais exportaram a primeira máscara completa, idêntica à
saída Mac FP16 e aprovada contra PyTorch. As dez máscaras das chamadas aquecidas
não foram exportadas individualmente para comparação numérica. A proveniência e
essa distinção estão no [relatório de fidelidade do build final](../validation/mlx/volumes/ct461-ipad-final-build-fidelity-summary.json).

Em protocolos separados, cancelar durante a inferência preservou a máscara
anterior, removeu temporários e zerou memória/cache MLX. O worker terminou em
54,09 ms após cancelamento direto e 68,31 ms após notificação UIKit de memória.
A mudança publicada para “Cancelando…” ocorreu em menos de 0,04 ms, mas isso
não mede o instante de apresentação na tela. A notificação injetada testa o
observador do app; não demonstra comportamento sob pressão real do sistema.

O [smoke do build posterior](../validation/mlx/ipad-post-lifecycle-smoke.json),
`fbc81a17…08b4`, terminou em 15,487 s, com
[máscara idêntica ao protocolo anterior](../validation/mlx/volumes/ct461-ipad-post-lifecycle-smoke-fidelity-summary.json).
Esse run registrou uma janela com key window em `foregroundInactive`. O protocolo
anterior não registrou esse estado, portanto não se atribui a ele uma janela ativa
ou inativa por inferência. A inspeção da composição real da tela continua pendente.

No mesmo build posterior, os estados térmicos `serious` e `critical`,
[injetados pelo lab](../validation/mlx/ipad-thermal-policy.json), recusaram novas
chamadas e cancelaram o worker em 55,65 e 53,84 ms. O hardware permaneceu nominal.
O [background real por CoreDevice](../validation/mlx/ipad-background.json) também
cancelou a segunda inferência: o worker terminou em 968,86 ms, preservando a
máscara e zerando temporários, memória ativa e cache MLX. O mesmo processo Isis
foi reativado, sem alteração das configurações de rede.

A baseline técnica antiga foi encerrada por jetsam `per-process-limit`. O CSV
registrou pico de 4,847 GiB antes do encerramento. Esse resultado negativo não
é uma medida da pipeline MLX e não foi repetido desnecessariamente. Os traces e
relatórios brutos do sistema permanecem privados.
O caminho técnico agora aplica admissão antes da alocação Double. No mesmo iPad,
recusou o exame grande com mensagem de orçamento e pico de 511,14 MiB, sem jetsam.

## Reproduzir a validação por volume

```sh
cd MLX
xcodebuild -scheme ts-mlx-volume-validate -configuration Release \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath ../.mlx-validation/mac/DerivedData -jobs 2 build
cd ..
.mlx-validation/mac/DerivedData/Build/Products/Release/ts-mlx-volume-validate \
  .mlx-models/total-fast-fp32 .mlx-models/source/example_ct.nii.gz \
  .mlx-validation/volumes/final-fp32/example_ct
```

Execute os outros dois casos antes do comparador. Consulte o script de comparação para a opção
de métricas de superfície. Os dados privados, pesos, builds e relatórios brutos permanecem
ignorados pelo Git. Não há workflow de CI hospedado nem distribuição pela App Store.

Restam os gates de tela ativa, alinhamento visual/gestos, Files, troca real de
série, hitches, modo avião e pressão real de memória. A
[matriz de entrega](MLX_DELIVERY_MATRIX.md) registra essas pendências por issue.
O [probe físico](../validation/mlx/device-ui-probe-attempts.json) falhou duas vezes
antes dos testes, com `Timed out while enabling automation mode`. A captura USB
alternativa não forneceu imagem utilizável. Nenhuma configuração de rede foi alterada.
As [duas tentativas de Allocations](../validation/mlx/ipad-allocations-attempts.json)
não coletaram stacks: o attach não localizou o PID e a rota de lançamento pelo
Instruments não iniciou o app. O inventário estático não é apresentado como
atribuição de alocações observada no runtime.
As issues permanecem abertas enquanto seus critérios específicos não tiverem evidência.
