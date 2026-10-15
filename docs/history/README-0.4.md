# TotalSegmentator Swift: implementação experimental

Runtime experimental de volumes e inferência em Swift. O backend MLX executa o modelo
anatômico `total/fast` de 3 mm no iPad físico. O core CPU mantém grafos nnU-Net,
importação de checkpoints, reamostragem e as configurações históricas total/total_mr,
além dos recursos DICOM, ZIP e BLAS.

Pesos treinados são preparados localmente e não versionados no Git. A migração integral
continua pendente; este projeto não substitui o plugin instalado Horos/OsiriX.

A referência histórica continua sendo `ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev`, commit
`b9e0de67059799e93e63a9f09bbfd99a300312d9`. A árvore Python histórica e a distribuição 2.18.0 instalada
pelo plugin não são equivalentes; este pacote não alega paridade automática com nenhuma delas.

## MLX Swift no iPad

O caminho anatômico nativo implementa **total/fast, Dataset297, fold 0, 3 mm e 117 estruturas**.
O pacote Apple independente está em [`MLX/`](MLX/README.md), e a integração está na cópia local
irmã `Isis-DICOM-Viewer-TotalSegmentator-Swift`. Pesos oficiais são preparados com Python no Mac;
a inferência e a sobreposição no aplicativo usam somente código nativo.

Veja [implementação, limites e evidências](docs/MLX_IOS_IMPLEMENTATION.md),
[conversão dos pesos](docs/MLX_MODEL_CONVERSION.md) e
[roadmap no GitHub](https://github.com/ThalesMMS/TotalSegmentator-Swift/issues/1).
O core CPU histórico abaixo permanece disponível como referência. Os resultados do modelo
anatômico não se confundem com os fixtures de threshold das demonstrações.

## Executar as demonstrações sem Python

Requisitos nativos: Swift, zlib e BLAS. No macOS e iOS, o código seleciona **Accelerate** e
a zlib do SDK Apple; no Linux, usa os headers/biblioteca **CBLAS** e CZlib.
A biblioteca declara suporte a iOS 17+; o app de testes Isis requer iOS 26+.
O build macOS e a demonstração DICOM sem Python foram executados localmente.
Em Debian/Ubuntu, os pacotes de desenvolvimento usados pelo manifest são `zlib1g-dev` e `libblas-dev`.

```bash
cd TotalSegmentator-Swift
swift build -j 2
bash scripts/run_demo.sh
bash scripts/run_dicom_demo.sh
```

O primeiro script gera NIfTI. O segundo lê um ZIP com DICOM sintético e gera NIfTI, RTSTRUCT e DICOM SEG,
com proveniência, num diretório temporário novo. Durante a inferência, o segundo script usa um PATH
sem Python ou unzip. Os dados são artificiais e o modelo apenas calcula `foreground = intensidade > 0`;
não existe segmentação anatômica treinada nessas demonstrações.

```bash
.build/debug/ts-swift --capabilities
.build/debug/ts-swift segment --help
.build/debug/ts-swift export-dicom --help
```

## Pipeline e fronteiras

```text
NIfTI / diretório DICOM / ZIP DICOM suportado
 → validação de geometria, identidade da série e integridade
 → dependências exportadas: modelo preliminar de crop / máscara / canais de cascata
 → crop físico, orientação canônica e reamostragem externa explícita
 → preparação nnU-Net: transposição, máscara não nula, crop, normalização e separate-z
 → patches, kernels Swift/BLAS, folds, espelhamentos permitidos e blending gaussiano
 → reamostragem dos LOGITS antes do argmax, restauração das transposições e crops
 → combinação ordenada de partes, classes globais, ROI subset e máscaras posteriores
 → NIfTI ou DICOM derivado + estatísticas opcionais + proveniência
```

Não há interpretação de Python, execução de nnU-Net/PyTorch, download de pesos ou fallback para o backend
original durante esse pipeline. zlib e BLAS são bibliotecas nativas. Python fica nos testes, na conversão
de representações dos adapters e nas ferramentas offline de exportação/montagem.

O runtime não adivinha os planos de uma rede. Ele exige bundles compatíveis; funções ausentes são recusadas.
No caminho CPU histórico, a precisão é float32 em etapas de preparação e Double nos kernels. Para esse caminho, não foi demonstrada equivalência
bit a bit com nnU-Net, Gaussian float16 ou pesos clínicos reais.

## Integridade do payload

`MANIFEST.sha256` cobre os arquivos versionados deste diretório, exceto o próprio manifesto.
No diretório do pacote, execute `shasum -a 256 -c MANIFEST.sha256` para conferir os bytes
do snapshot presente. Regenere esse inventário ao alterar ou completar o payload.
Os hashes verificam integridade; não comprovam autenticidade nem execução dos testes históricos.

## Testes executados

**865 casos aprovados em build debug normal e em uma build limpa independente, sem falhas, erros ou skips.**
São **14 casos originais inalterados e 851 próprios**, não a suíte original completa.
Os quatro arquivos originais incluídos são verificados por seus hashes Git.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tests.txt
OMP_NUM_THREADS=1 bash scripts/test.sh
```

Os testes originais de CUDA/MPS usam mocks e não demonstram processamento GPU. Os testes novos de NIfTI
executam nibabel real; a versão usada foi `5.5.0.dev129+g1d7baa6d0`, de um artefato oficial verificado por SHA-256.
Os detalhes estão em `validation/round4/environment.json`. Naquele ambiente histórico,
pydicom, nnunetv2 e dynamic-network-architectures não estavam instalados. O ambiente
offline MLX atual é separado e está fixado em `requirements-mlx-export.txt`.

Os 182 testes adicionados nesta etapa incluem 82 de reamostragem, 72 de checkpoints/arquiteturas
e 28 de receitas/importação histórica. O histórico inclui tentativas intermediárias com falhas. A evidência final desta etapa é
`validation/round4/clean-tests.xml`, acompanhada de `clean-build.log`, `clean-tests.log` e `results.json`.
Não some contagens de execuções repetidas. Nenhum workflow CI foi criado.

## DICOM: entrada e saída implementadas

Esta seção descreve o leitor/exportador independente do core CPU. O fork Isis usa
seu leitor GDCM existente, que também decodificou o CT JPEG 2000 do teste físico.

Entrada: Part 10, CT/MR clássicos, single-frame, monocromático, 8/16 bits, signed/unsigned e slope/intercept.
Transfer syntaxes: Implicit VR LE, Explicit VR LE, Explicit VR BE, Deflated Explicit VR LE e RLE Lossless.
A ordenação dos cortes é física. É exigida uma única série com ao menos dois planos, geometria ortogonal
uniforme e identidades consistentes. A leitura de sequências não permite que atributos internos substituam
os atributos de geometria de nível superior.

ZIP: arquivos ZIP32 de disco único, Stored/Deflate, nomes ASCII ou UTF-8 sinalizado, CRC e cabeçalhos
local/central conferidos. Links, traversal, aliases de arquivos, sobreposição de registros, arquivos
criptografados/ZIP64, tamanhos excedidos e dados inconsistentes são recusados. A expansão é privada e removida
após o processamento. Limites: 1 GiB do ZIP, 512 MiB por entrada, 4 GiB expandidos e 10.000 entradas.

RTSTRUCT: contornos nas bordas físicas dos voxels, referências às imagens e **CLOSEDPLANAR_XOR** para regiões
com cavidades. DICOM SEG: binário, referências por frame, dimensões/segmentos e empacotamento contínuo de 1 bit.
A exportação exige que a máscara esteja no mesmo grid físico da série, permitindo permutações/inversões de eixos,
mas não deslocamentos ou reamostragem implícita. Sem códigos anatômicos fornecidos, são usados códigos locais
`99TSSWIFT`, nunca códigos SNOMED inventados.

```bash
# Exemplo estrutural: use uma segmentação e sua série de origem reais e compatíveis.
.build/debug/ts-swift export-dicom \
  --input segmentation.nii.gz --reference source_dicom \
  --output segmentation.dcm --format dicom_seg
```

**Ainda recusados:** JPEG/JPEG-LS/JPEG2000, enhanced/multiframe, dados sem Part 10, mosaicos/scouts,
modality LUT/real-world-value transforms, espaçamento irregular e gantry tilt/shear. A validação geométrica
não detecta toda ausência uniforme/periódica de cortes. Não houve teste com corpus de scanners, pydicom,
dciodvfy, importação no Horos/OsiriX ou auditoria completa dos IODs DICOM. Não usar como componente assistencial validado.

## Modelos reais: conversão e composição são etapas explícitas

A nova rota `tools/export_nnunet_checkpoint.py` extrai checkpoints com
**`torch.load(weights_only=True)`** e pede ao Swift que construa os grafos de
**PlainConvUNet / ResidualEncoderUNet (BasicBlockD)**. Não importa nnunetv2, DNA ou o treinador.
A inferência do bundle convertido continua totalmente nativa.

`tools/import_totalsegmentator_weights.py` agora localiza pesos **locais**, confere classes,
treinador/configuração, converte folds e monta as seis configurações históricas `total`/`total_mr`
(standard, fast, fastest). Exige `--reference historical-b9e0de6`: não é uma promessa de
compatibilidade com o backend 2.18.0 instalado no plugin.

```bash
python -m pip install -r requirements-direct-export.txt
export TS_SWIFT_BIN="$PWD/.build/debug/ts-swift"

python tools/import_totalsegmentator_weights.py \
  --weights /caminho/para/diretorios_Dataset \
  --reference historical-b9e0de6 --task total --profile fast \
  --output native_models/total_fast

.build/debug/ts-swift segment \
  -i input.nii.gz -o output_novo.nii.gz --ml --device cpu \
  --model native_models/total_fast --task total --fast
```

Na validação histórica deste importador CPU, os checkpoints foram gerados por redes pequenas
treinadas em dados sintéticos, com uma referência PyTorch adaptada do código de DNA.
Essa validação histórica não executou pesos anatômicos. A implementação MLX descrita no início
deste documento usa pesos oficiais e tem referências PyTorch reais e execução física no iPad.
Uma demonstração reprodutível adicional gera um checkpoint **sintético treinado**, converte-o,
executa a CLI Swift com PATH sem Python e compara o resultado com PyTorch (exige os requisitos de teste):

```bash
OMP_NUM_THREADS=1 python tools/validate_checkpoint_demo.py \
  --output-dir /tmp/um-diretorio-novo-para-checkpoint-demo
```

Ela mediu erro máximo dos logits de `9.5167266e-7` e zero voxels diferentes. É um caso sintético,
não uma medida de Dice em exames ou pesos anatômicos. Os detalhes, limites de metadados, treinadores revisados, layouts e flags estão em
[`docs/CHECKPOINT_CONVERSION.md`](docs/CHECKPOINT_CONVERSION.md).

### Exportador pelo predictor oficial (rota anterior)


`tools/export_nnunet_bundle.py` usa Python/PyTorch/nnU-Net **offline** para exportar um diretório treinado
confiável. Requer `--trusted-checkpoints`, porque o carregamento de checkpoints pelo nnU-Net pode executar pickle.
Não renomeie `.pth` para safetensors. A validação histórica deste exportador não
executou a inicialização com checkpoint anatômico. As referências anatômicas do
caminho MLX atual usam o checkpoint e a implementação oficial fixados, como
descrito em `docs/MLX_MODEL_CONVERSION.md`.

Os exportadores aceitam apenas os operadores, readers e planos listados no código. Tarefas regionais, readers
customizados e tradução automática de `previous_stage` continuam recusados. O suporte nativo a cascata exige
um bundle montado explicitamente com os canais/planos corretos; ele não transforma um export incompatível em válido.

`tools/compose_task_bundle.py` reúne partes já exportadas, remapeia IDs mantendo os nomes anatômicos,
incorpora dependências e valida o manifesto nativamente antes de publicar. Não resolve receitas de tarefas
2.18.0 automaticamente. Consulte `docs/TASK_COMPOSITION.md` e `docs/MODEL_BUNDLE.md`.

```bash
python tools/compose_task_bundle.py \
  --spec composition.json --output native_models/my_task \
  --native .build/debug/ts-swift

python tools/build_model_registry.py --root native_models my_task

.build/debug/ts-swift segment \
  -i input.nii.gz -o output.nii.gz --ml \
  --model-root native_models --task my_task --device cpu
```

Registro e saídas existentes não são atualizados/sobrescritos pelas ferramentas. Selecione destinos novos.
O perfil solicitado precisa coincidir exatamente com `standard`, `fast` ou `fastest` no bundle.
Os hashes de todos os artefatos declarados, inclusive proveniência adicional, são conferidos.
Eles demonstram integridade em relação ao manifesto, não autenticidade do fornecedor nem licença.

## API Python

```bash
export PYTHONPATH="$PWD/adapters"
export TS_SWIFT_BIN="$PWD/.build/debug/ts-swift"
```

```python
from totalsegmentator.python_api import totalsegmentator

image = totalsegmentator(
    "input.nii.gz", "output.nii.gz", ml=True, task="my_task", device="cpu",
    native_model_root="native_models", quiet=True,
)
```

Também existe `native_model_directory` para um bundle individual. `native_dicom_reference` informa a série
quando a entrada é NIfTI e a saída solicitada é `rtstruct`/`dicom_seg`. Objetos nibabel são aceitos e retornados;
seus cálculos de processamento são encaminhados ao Swift. Nem todas as flags/semânticas da API original foram portadas.

## CPU e benchmark

Convoluções usam GEMM em tiles limitados. O kernel escalar continua disponível para auditoria:

```bash
TS_SWIFT_CONVOLUTION_BACKEND=reference bash scripts/test.sh
```

O microbenchmark histórico da etapa 0.3, de uma Conv3D sintética em Linux/debug, três repetições, mediu medianas de **0,957 s**
(escalar) e **0,353 s** (CBLAS), razão **2,71×**, incluindo processo/transporte/carregamento do grafo.
Isso não é uma estimativa para volumes clínicos, modelos TotalSegmentator ou macOS.
Esse benchmark histórico mede o backend CPU; as medições MLX/Metal ficam na documentação iOS.
O comando reprodutível está em `tools/benchmark_convolution.py`; relatório em `validation/round3/benchmark.json`.

## O que falta para o aceite integral

Pesos reais, configuração completa de cada tarefa/versão, Dice end-to-end no corpus original, toda a suíte
original sobre o backend Swift, variantes não portadas de nnU-Net, licenciamento/downloads, radiomics,
registro, previews e utilitários restantes. O bridge do plugin continua sem substituição, e não houve
build/assinatura/instalação ou teste em Horos/OsiriX. Bibliotecas e parsers não foram auditados como fronteira
para arquivos hostis. Ver `RELATORIO.md` e `docs/MIGRATION_MATRIX.md`.
