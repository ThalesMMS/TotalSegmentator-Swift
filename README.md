# TotalSegmentator Swift — implementação parcial experimental

**Este pacote NÃO é uma reimplementação completa do TotalSegmentator e NÃO substitui o plugin OsiriX/Horos.**
A chamada de alto nível `totalsegmentator(...)` ainda não foi implementada. Ela falha explicitamente, em vez de executar silenciosamente o backend Python anterior.

O resultado desta entrega é um núcleo Swift compilável, adaptadores Python, um executor de redes 3D e testes diferenciais. Todos os testes incluídos são escritos em Python. A implementação foi baseada no snapshot `b9e0de67059799e93e63a9f09bbfd99a300312d9` de `ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev`.

## Qual backend este trabalho tomou como referência?

**A pasta `totalsegmentator/` da raiz é um backend histórico de referência. O plugin não executa essa pasta: ele instala e executa a distribuição TotalSegmentator 2.18.0 fixada pelos manifests do ambiente.** Essa distinção está documentada em `BACKEND_UPGRADE_2_18_0.md` no commit de referência. Portanto, mesmo uma tradução integral da pasta raiz não substituiria automaticamente o runtime instalado. A integração no plugin e a paridade com a distribuição 2.18.0 precisam ser tratadas separadamente.

Os **45 mapas de classes** desta entrega são os dados da pasta histórica, validados pelos testes dessa pasta. Não devem ser confundidos com as **45 tarefas expostas pelo plugin atualizado**: o mesmo número não prova que os registros ou os modelos sejam equivalentes.

## Resultado verificado

A execução final de `TS_CONFIGURATION=release bash scripts/test.sh` terminou com **172 passed**, sem falhas ou skips nessa seleção. Esse número se divide em **13 testes originais** e **159 testes novos**. **Não representa aprovação da suíte completa original.** Consulte `validation/final-tests.log`, `validation/pytest-junit.xml` e `RELATORIO.md`.

Os três arquivos originais copiados mantêm exatamente os bytes do repositório; `tools/verify_upstream_copies.py` verifica seus hashes Git. Os seis casos originais que usam mocks de CUDA/MPS verificam contratos do adaptador, **não** processamento GPU.

## Implementado

| Área | Implementação entregue |
|---|---|
| Volumes | Tensores C-order, shapes/strides, transposição, flip, inserção, concatenação e affine 4×4 |
| Geometria | Inversão, espaçamento, transformações, reorientação e manutenção de coordenadas físicas em recortes |
| Recortes | Bounding box, crop, uncrop e núcleo de crop por máscara |
| Pós-processamento | Componentes conexas, maior componente, filtro por tamanho, morfologia binária e máscara de pele |
| Reamostragem | Splines de ordens 0–5 em CPU, extensão `nearest`, coordenadas equivalentes a `ndimage.zoom(grid_mode=False)` |
| Catálogos | 45 mapas de classes, metadados de 14 modelos comerciais e todos os oito exports verificados pelos hashes originais |
| NIfTI | Leitura/escrita NIfTI-1 single-file, gzip, diferentes tipos escalares, endian, scaling, affine e extensão XML de labels |
| ROIs | Projeção RAS/LPS sobre planos do viewer, máscaras `.raw` e manifesto de brush ROIs |
| Estatísticas | Volume e intensidade média/mediana, incluindo o contrato de conversão inicial para int16 |
| Redes | Leitura de safetensors, Conv3D, ConvTranspose3D, normalização, ativações, pooling, concatenações e conexões residuais |
| Inferência por patches | Janelas deslizantes, sobreposição, pesos gaussianos, espelhamentos e ensemble de logits |
| Interoperabilidade | Biblioteca SwiftPM e processo local JSON-lines para os adaptadores Python |

Os kernels de convolução, interpolação, morfologia, projeção de máscaras e estatísticas são executados em Swift. O processo nativo não importa nem inicia Python. Os adaptadores usam Python/NumPy para transporte, conversão de tipos e compatibilidade de interfaces. O exportador de redes usa PyTorch **antes** da execução nativa. A compressão gzip utiliza a zlib do sistema.

## Não implementado / não validado

O gerenciador completo de tarefas do TotalSegmentator, a leitura de `plans.json`/configurações nnU-Net, a sequência completa de pré/pós-processamento, resampling anisotrópico `separate-z`, seleção/obtenção dos modelos treinados, CLI original completo, DICOM → NIfTI, RTSTRUCT/DICOM SEG, PyRadiomics, registro, previews VTK e a integração no plugin não estão concluídos.

**Não foi executado um exame clínico com pesos reais do TotalSegmentator. Não foi demonstrado Dice > 0,99 no corpus original.** A pequena U-Net do teste é sintética: seu erro máximo em relação ao PyTorch foi `3.84346372e-07`; isso valida aquele executor/caso, não a equivalência do pipeline clínico completo.

O runtime de redes é uma implementação **CPU de referência** em Double, sem Metal/MPS/CUDA/CoreML. Não há promessa de desempenho adequado para volumes clínicos grandes. O transporte JSON/base64 copia os volumes e destina-se principalmente a testes e integração inicial; a biblioteca Swift direta evita esse transporte.

A compilação e os testes desta entrega foram executados em Linux x86_64 com Swift 6.2.1 e Python 3.13.5. O pacote declara macOS 14 e modo de linguagem Swift 5; **não foi compilado nem testado no macOS, OsiriX ou Horos nesta entrega**. Python 3.13.5 também não valida o ambiente Python 3.11/3.12 do plugin original.

## Compilar e testar

Requisitos nativos: Swift 5.9+ e headers/biblioteca zlib; a versão efetivamente testada foi Swift 6.2.1. Requisitos dos testes: Python, NumPy, SciPy, pytest, PyTorch e safetensors. Para interoperabilidade com objetos NIfTI Python reais, instale adicionalmente nibabel.

```bash
cd TotalSegmentator-Swift
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tests.txt

# Build debug e a seleção explicitamente validada de testes.
bash scripts/test.sh

# Build otimizado e os mesmos testes.
TS_CONFIGURATION=release bash scripts/test.sh
```

O build release do script usa `-Xswiftc -no-whole-module-optimization` para manter a compilação dividida por arquivo. Não há workflows de CI adicionados.

```bash
.build/release/ts-swift --capabilities
printf '%s\n' '{"operation":"validate_device","value":"gpu:0"}' | .build/release/ts-swift
```

Aceitar a sintaxe `gpu:0` não significa que exista um kernel GPU neste pacote.

## Usar os adaptadores

```bash
export PYTHONPATH="$PWD/adapters"
export TS_SWIFT_BIN="$PWD/.build/release/ts-swift"
python - <<'PY'
import numpy as np
from totalsegmentator.cropping import get_bbox_from_mask
from totalsegmentator.postprocessing import keep_largest_blob
mask = np.zeros((8, 8, 8), dtype=np.uint8)
mask[2:5, 3:6, 1:4] = 1
print(get_bbox_from_mask(mask, outside_value=0))
print(keep_largest_blob(mask).sum())
PY
```

`TS_SWIFT_TIMEOUT` controla o timeout de uma requisição do adaptador; o padrão é 120 segundos. Nenhum serviço de rede é exposto.

## Testar o checkout original sem alterar seus testes

O ZIP não contém uma cópia integral do repositório privado. Coloque o pacote ao lado do checkout original, no commit fixado, e use:

```bash
python scripts/run_upstream.py ../TotalSegmentator-OsiriX-Horos-Plugin-dev \
  tests/test_device_type.py \
  tests/test_map_to_binary.py \
  tests/test_resampling_backend_selection.py -q

# Execução de toda a suíte original: ESPERAM-SE FALHAS com este port parcial.
python scripts/run_upstream.py ../TotalSegmentator-OsiriX-Horos-Plugin-dev
```

O runner importa os adaptadores antes do backend original, não modifica os testes e não converte falhas em skips/xfails. Operações não portadas falham. O diretório do checkout é usado para os testes que inspecionam arquivos de código do plugin. **Um teste que apenas lê uma predição antiga não certifica que ela foi gerada em Swift.** A validação end-to-end precisa produzir resultados novos pelo pipeline nativo completo, ainda ausente.

O teste original que verifica o tamanho dos arquivos não é contado na seleção standalone: seus diretórios de origem só existem no checkout completo. Um teste novo verifica efetivamente o limite de 1.000 linhas por arquivo nos diretórios deste pacote.

## Exportar e executar uma rede suportada

```python
# Executado no ambiente Python que já contém uma rede PyTorch inicializada.
from tools.export_torch_graph import export_network
network.eval()
export_network(network, "exported_model")
```

O diretório resultante contém `graph.json` e `weights.safetensors`. O exportador rejeita operadores desconhecidos. Não se deve interpretar um export bem-sucedido como validação do modelo real: é necessário comparar os logits e a segmentação com a referência e preservar o contrato de preprocessing.

```python
from totalsegmentator.python_api import predict_preprocessed
logits = predict_preprocessed(
    data_ncdhw,                    # tensor já preparado para o modelo; não um DICOM bruto
    "exported_model",
    patch_size=(64, 64, 64),
    mirror_axes=(0, 1, 2),
)
```

## Estrutura

```text
Sources/TotalSegmentatorCore/    Algoritmos, I/O e execução de redes em Swift
Sources/TotalSegmentatorRPC/     CLI de transporte JSON-lines
Sources/CZlib/                  Ligação com zlib do sistema
adapters/totalsegmentator/       Interfaces Python sobre o executável Swift
python_tests/upstream/           Três arquivos originais, byte a byte
python_tests/test_*.py           Testes diferenciais novos
scripts/                        Build, testes e runner do checkout original
tools/                          Exportador e verificação de integridade
validation/                     Logs, JUnit e evidências de execução
docs/MIGRATION_MATRIX.md        Situação por módulo original
```

Não houve commit, push, pull request nem alteração do backend do repositório GitHub. Nenhum modelo treinado, dado de paciente, SDK proprietário ou framework do viewer está incluído. Esta entrega é material de desenvolvimento, não um plugin pronto para uso assistencial.
