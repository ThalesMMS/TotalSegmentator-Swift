# TotalSegmentator Swift — continuação 0.2 experimental

**Agora há um pipeline executável de entrada → preparação → inferência Swift → restauração → saída.**
Ele aceita **bundles de modelos previamente exportados**, com um contrato explícito e limitado.
**Ainda não é substituto integral do TotalSegmentator nem do plugin OsiriX/Horos.**
Não foram obtidos ou executados pesos treinados do TotalSegmentator, nem aprovada sua suíte end-to-end completa.

A diferença para a entrega anterior é concreta: `totalsegmentator(...)` deixou de ser um bloqueio incondicional.
A API Python e a CLI chamam a nova orquestração nativa quando há um bundle compatível e opções suportadas.
Sem bundle, ou diante de uma funcionalidade não implementada, retornam erro explícito. **Não existe fallback para inferência Python.**

## Começar sem Python

A demonstração acompanha um volume artificial e um modelo minúsculo com pesos definidos manualmente.
Não contém imagens de pacientes nem um segmentador anatômico.

```bash
cd TotalSegmentator-Swift
bash scripts/run_demo.sh
```

O script compila em debug e cria um diretório temporário novo com a segmentação NIfTI e sua proveniência.
A regra da demonstração é simplesmente `foreground = intensidade > 0`. Veja `examples/synthetic/expected.json`.

Também é possível chamar diretamente:

```bash
swift build -j 2
OUT_DIR="$(mktemp -d)"
.build/debug/ts-swift segment \
  -i examples/synthetic/input.nii.gz \
  -o "$OUT_DIR/segmentation.nii.gz" \
  --model examples/synthetic/model --task synthetic --ml

.build/debug/ts-swift --capabilities
.build/debug/ts-swift segment --help
```

Swift e a zlib do sistema são os requisitos do runtime. Python, PyTorch, SciPy e NumPy **não são usados pela inferência nativa**.
Nesta sessão a compilação foi executada com Swift 6.2.1 em Linux x86_64. O manifest declara macOS 14 e Swift tools 5.9;
a compilação no macOS e a integração com os viewers permanecem não verificadas.

## Pipeline implementado

```text
NIfTI ou diretório DICOM clássico suportado
  → leitura e validação de geometria/intensidades
  → orientação canônica opcional e reamostragem externa explícita
  → XYZ → ZYX → transpose_forward do plano
  → máscara não nula + preenchimento de cavidades + bounding box
  → normalização por canal e reamostragem anisotrópica
  → patches + grafo congelado Swift + ensemble de folds + espelhamentos opcionais
  → interpolação dos logits ANTES de argmax
  → mapeamento de classes, uncrop e inversão das transposições
  → combinação de partes, filtragem de ROIs e restauração da geometria original
  → NIfTI multilabel ou máscaras por classe + estatísticas opcionais + proveniência
```

Normalizações: CT com média/desvio/percentis de treinamento, Z-score com ou sem máscara,
identidade, reescala 0–1 e RGB 0–1. Não se estimam automaticamente os parâmetros CT a partir do paciente.

O reamostrador nnU-Net implementado separa o eixo de maior espaçamento quando solicitado,
usa coordenadas de centro de voxel e distingue intensidades/logits de máscaras por classe.
Empates entre eixos anisotrópicos e opções desconhecidas têm tratamento explícito.
Isso **não** implementa todas as variantes e otimizações de reamostragem de todas as versões nnU-Net.

Os kernels Swift anteriores continuam presentes: convoluções 3D/transpostas, normalização,
ativações, pooling, concatenação, conexões residuais, safetensors, recortes, morfologia,
projeção de brush ROIs, catálogos e estatísticas. A rede usa CPU e acumuladores Double;
a preparação emula etapas float32. Não há Metal, MPS, CoreML ou CUDA.

## Entrada DICOM: escopo estrito

Suportado nesta continuação: arquivos Part 10 com `DICM`, **classic CT Image Storage ou MR Image Storage**,
Explicit VR Little Endian ou Implicit VR Little Endian, single-frame, monocromáticos, pixels nativos
8/16 bits, inclusive signed e BitsStored menor que BitsAllocated, e transformação linear slope/intercept.
O diretório deve conter uma única série, com pelo menos dois planos. A ordem dos arquivos e InstanceNumber
não definem o eixo Z: a ordenação é física, com ImagePositionPatient e ImageOrientationPatient.
A affine é montada em RAS, a partir da geometria DICOM LPS e PixelSpacing linha/coluna.

**Recusado:** JPEG/JPEG-LS/JPEG2000/RLE, deflated, big endian, datasets sem Part 10,
enhanced/multiframe, ZIP, mosaicos, localizadores/scouts, LUT de modalidade, real-world-value mapping,
geometrias inclinadas/sheared, espaçamento irregular e sequências de comprimento indefinido.
Sequências de comprimento definido podem ser ignoradas sem interpretar atributos aninhados como atributos da imagem.
Diretórios mistos, links simbólicos, identidades inconsistentes e dados truncados também são recusados.

Os testes DICOM usam bytes sintéticos construídos independentemente com `struct`; não são um corpus de scanners.
A geometria não comprova completude da aquisição: por exemplo, não é possível detectar toda ausência periódica
uniforme de slices apenas a partir dos arquivos fornecidos. Não há saída RTSTRUCT ou DICOM SEG nesta versão.

## API Python compatível apenas com o subconjunto implementado

Para objetos NIfTI reais, instale nibabel em um ambiente apropriado:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-interop.txt
export PYTHONPATH="$PWD/adapters"
export TS_SWIFT_BIN="$PWD/.build/debug/ts-swift"
```

```python
from totalsegmentator.python_api import totalsegmentator

segmentation = totalsegmentator(
    input="examples/synthetic/input.nii.gz",
    output="/tmp/a-new-output-path.nii.gz",  # O destino não pode existir.
    task="synthetic",
    ml=True,
    device="cpu",                         # Necessário; não há GPU nativa.
    native_model_directory="examples/synthetic/model",
)
```

A variável `TS_SWIFT_MODEL_DIR` pode substituir `native_model_directory`.
A assinatura histórica foi conservada e recebeu esse argumento adicional keyword-only.
O retorno é um `nibabel.Nifti1Image`; os voxels e o XML de labels são produzidos em Swift.
A instalação de nibabel não foi possível neste ambiente; a adaptação de objetos foi testada com objetos simulados,
**não** com nibabel real. A CLI nativa não precisa de nibabel.

O subconjunto aceita `input`, `output`, `ml`, `task`, `fast`/`fastest`, `roi_subset`, `statistics`,
`statistics_exclude_masks_at_border`, `stats_aggregation`, `skip_saving`, `quiet` e `device='cpu'`.
Perfis fast/fastest precisam de um bundle explicitamente correspondente; não se substituem pesos ou planos silenciosamente.
Os argumentos de número de threads são aceitos para compatibilidade, mas não implementam paralelismo neste executor serial.

Funções não conectadas ao pipeline, como `preview`, `radiomics`, `body_seg`, `force_split`,
`robust_crop`, `v1_order`, `save_probabilities` e caminhos de cascade, falham explicitamente.
A política integral de licenças não foi portada: tarefas marcadas como restritas e entradas do catálogo
comercial histórico são recusadas, em vez de autorizadas por uma chave não verificada.

Os wrappers de recorte, pós-processamento, estatísticas, reamostragem, `resample_img_nnunet`,
XML de labels, DICOM→NIfTI e ROIs continuam encaminhando o cálculo ao Swift.
Nem todas as funções e importações da distribuição Python original estão implementadas.

## Exportar um modelo nnU-Net existente

`tools/export_nnunet_bundle.py` lê um **predictor nnU-Net inicializado**, traduz o subconjunto suportado
por seus planos/configuração/dataset, exporta cada fold para grafo + safetensors e registra SHA-256 dos artefatos.
`tools/export_torch_graph.py` também pode exportar diretamente módulos PyTorch compatíveis.
Essas ferramentas pertencem à conversão **offline**, não à inferência nativa.

```bash
# Use o ambiente compatível com o nnU-Net que produziu seu checkpoint.
python tools/export_nnunet_bundle.py \
  --source /caminho/para/modelo-nnunet-confiavel \
  --output /caminho/novo/bundle-swift \
  --task nome_da_tarefa --profile standard --folds 0 \
  --trusted-checkpoints
```

**Checkpoint `.pth` pode executar código pickle durante sua carga pelo nnU-Net.** A flag de confiança é obrigatória,
e arquivos de origem desconhecida não devem ser carregados. O runtime Swift não carrega `.pth`/pickle.
O script não baixa pesos nem contorna permissões/licenças.

Este comando é uma interface de conversão, **não** uma receita automática para reproduzir qualquer tarefa TotalSegmentator.
Orientação, resampling externo, int32 intermediário, partes e operações adicionais devem corresponder à configuração
exata da tarefa. `--outer-spacing` usa XYZ canônico; `spacing` nos planos usa o layout transposto do modelo.
Veja `docs/MODEL_BUNDLE.md` antes de montar uma tarefa real.

**Limitação da validação:** nnunetv2 e dynamic-network-architectures não estavam instalados nesta sessão.
O núcleo do exportador foi executado com modelos PyTorch reais e um objeto de teste com a interface do predictor;
não foi executada a inicialização a partir de um diretório nnU-Net treinado nem convertido um peso TotalSegmentator real.
Modelos com operadores FX, preprocessor, reader, resampler, regiões/ignore labels ou cascade não suportados são recusados.

## Testes e evidências

```bash
python -m pip install -r requirements-tests.txt
OMP_NUM_THREADS=1 bash scripts/test.sh
```

Resultado desta continuação: **414 passed**, sem falhas, erros ou skips na seleção executada.
São **13 casos originais inalterados + 401 casos próprios**, dos quais **242 novos nesta continuação**.

| Grupo | Casos |
|---|---:|
| Três arquivos originais, seleção já existente | 13 |
| Testes próprios da entrega anterior | 159 |
| Preparação/pipeline/orientações/saída | 108 |
| Exportador/API/SHA-256/labels/adapters | 57 |
| Pipeline U-Net contra referência, labels, múltiplos canais, estatísticas | 17 |
| DICOM sintético | 60 |
| **Total** | **414** |

Incluem as 48 permutações/flips de eixos, seis execuções de U-Net completa contra referência independente
PyTorch/SciPy/skimage, e inferências NIfTI e DICOM com `PATH` sem executáveis Python.
Isso **não** é prova de paridade clínica nem Dice > 0,99 nos exames originais.
Os seis casos originais de seleção GPU usam mocks e não demonstram execução GPU.

`validation/pytest-junit.xml` contém os casos individuais. `validation/final-tests.log` contém a execução atual.
`validation/previous/` preserva a evidência anterior de 172 casos; ela não deve ser confundida com a execução atual.
Os arquivos originais são verificados por `python tools/verify_upstream_copies.py`.
O teste de tamanho da árvore original não é contado sobre diretórios ausentes; há uma verificação própria da árvore entregue.

`scripts/run_upstream.py CHECKOUT` habilita os adapters para um checkout completo sem alterar seus testes;
a suíte completa ainda deverá falhar nas importações/operações não portadas. O runner não converte falhas em skips
nem considera uma predição antiga como inferência Swift recém-executada. O shim CLI precisa ser executável:
`chmod +x adapters/cli/TotalSegmentator`.

## Saídas e limitações operacionais

A saída por diretório inclui máscaras NIfTI individuais, `provenance.json` e `statistics.json` opcional.
A saída multilabel inclui o arquivo indicado e sidecars `<arquivo>.provenance.json` e `<arquivo>.statistics.json`.
Esses nomes de sidecar diferem de alguns caminhos históricos da CLI Python.
Destinos existentes são recusados; não há exclusão automática de resultados anteriores.
A publicação usa staging e rollback em erros comuns; **vários sidecars não formam uma transação atômica contra queda do processo**.

A proveniência informa task/profile, forma/affine, modelos/folds executados, hash do manifesto,
verificação dos artefatos carregados e ausência de runtime Python. Hashes detectam alterações em relação ao manifesto;
não são assinatura de autenticidade. Modelos manuais podem omitir hashes e são identificados como não verificados.
Para DICOM são incluídos UIDs de série/estudo/frame/slices, mas não PatientName; UIDs continuam sendo dados potencialmente identificáveis.

O parser não é um serviço endurecido para arquivos hostis. O tensor Double, carregamento de pesos e cópias de volumes
podem consumir muita memória. Não houve benchmark em volumes clínicos grandes, validação macOS/Horos/OsiriX,
teste de dependências do plugin Python 3.11/3.12, inferência clínica ou reconstrução dos bundles do plugin.

## Referência histórica versus plugin instalado

O snapshot de referência é `b9e0de67059799e93e63a9f09bbfd99a300312d9` do repositório solicitado.
A pasta raiz `totalsegmentator/` é histórica; o próprio `BACKEND_UPGRADE_2_18_0.md` informa que o plugin executa
uma distribuição instalada 2.18.0, não essa pasta. A paridade entre este pacote e esse runtime permanece pendente.
Os 45 mapas históricos aqui preservados não devem ser confundidos com as 45 tarefas do plugin atualizado.

Consulte `RELATORIO.md`, `docs/MIGRATION_MATRIX.md`, `docs/MODEL_BUNDLE.md` e `docs/SOURCES.md`.
Nenhum commit, push, pull request, CI, assinatura de bundle ou mudança no repositório remoto foi realizado.
