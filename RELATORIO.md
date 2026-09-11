# TotalSegmentator em Swift — entrega 0.4

**Data:** 10 de setembro de 2026.  
**Estado:** implementação parcial experimental; não é uma substituição integral nem um plugin instalado.  
**Entrada:** pacote `TotalSegmentator-Swift-03(1).zip` fornecido pelo usuário.  
**Referência histórica:** `ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev`, commit
`b9e0de67059799e93e63a9f09bbfd99a300312d9`.

## Resultado desta continuação

Foram acrescentados um construtor de arquiteturas nnU-Net em Swift, conversão direta de
checkpoints, reamostragem nativa compatível com as operações PyTorch implementadas e um
importador de pesos locais para seis configurações históricas de total/total_mr.

A seleção de validação passou de **683 para 865 casos**, com **zero falhas, erros ou skips**
na build de trabalho e em uma build limpa independente. São **14 casos originais e 851 próprios**;
a suíte original completa continua sem aprovação. Os quatro arquivos originais incluídos
permanecem byte a byte iguais aos blobs verificados; suas assertions não foram alteradas.

O código nativo contém **43 arquivos Swift / 4.434 linhas** em `Sources/`, contra
40 arquivos / 4.053 linhas na etapa 0.3. Contagens não incluem `Package.swift`, JSON de classes,
adapters ou ferramentas Python. Não devem ser interpretadas como percentual de migração.

**Não foram obtidos nem executados pesos anatômicos treinados do TotalSegmentator.** Foram
convertidos checkpoints de redes pequenas treinadas com dados sintéticos. nnunetv2 e a
biblioteca oficial dynamic-network-architectures não estavam instalados; a referência de
arquitetura é uma adaptação PyTorch dos arquivos upstream consultados. O predictor oficial
não foi executado. Não houve alteração, commit, push ou PR no repositório remoto.

## 1. Novas implementações

### 1.1 Construção do grafo em Swift

`NNUNetArchitecture.swift` constrói grafos nativos a partir de uma especificação de arquitetura
normalizada e tensores safetensors. O Swift não interpreta Python, pickle ou nomes dinâmicos
de módulos. O construtor implementa:

- PlainConvUNet 3D, incluindo encoder, transposições convolucionais, concatenação dos skips,
  decoder e cabeça final de segmentação.
- ResidualEncoderUNet 3D com BasicBlockD: stem, residual conv1/conv2, avgpool/projeção do skip,
  soma e decoder convencional.
- Convoluções com e sem bias, InstanceNorm/BatchNorm nos modos suportados, ReLU/LeakyReLU,
  ausência de normalização e dropout em modo eval.
- Validação de shapes, strides, divisibilidade dos patches, número de classes, parâmetros
  ausentes/inesperados, aliases divergentes e variâncias negativas.
- Verificação das cabeças de deep supervision presentes no checkpoint; somente a cabeça
  final é usada na inferência.

O runtime permanece uma implementação CPU com kernels em Double e CBLAS no Linux.
Os limites das arquiteturas são intencionais. Não há substituição silenciosa de GroupNorm,
GELU, BottleneckD, squeeze-excitation, decoder residual ou arquitetura desconhecida.

### 1.2 Conversor direto de checkpoints

`tools/export_nnunet_checkpoint.py` lê `plans.json`, `dataset.json` e os checkpoints de folds.
`tools/checkpoint_metadata.py` traduz planos antigos/modernos, normaliza nomes conhecidos de
pesos e remove duplicações de aliases idênticos e contadores válidos exclusivos de treinamento.

A extração usa **`torch.load(weights_only=True)`**, sem fallback para `weights_only=False`.
O conversor não importa nnunetv2, DNA ou a classe do treinador. Ele escreve safetensors e
pede ao executável Swift que construa o grafo. Antes de publicar o diretório final, confere
contratos, hashes e compatibilidade dos folds. O bundle inclui planos/dataset, arquitetura,
versão PyTorch, SHA-256 dos arquivos de origem e relatório de conversão.

Quatro nomes de treinadores foram revisados: nnUNetTrainer, nnUNetTrainerNoMirroring,
nnUNetTrainer_2000epochs_NoMirroring e nnUNetTrainer_4000epochs_NoMirroring. As variantes
NoMirroring consultadas alteram treinamento/espelhamento, não a construção da rede. Um nome
não prova que um fork manteve esse comportamento; autenticação do fornecedor e paridade
numérica continuam necessárias. Treinadores não revisados são recusados.

O exportador anterior pelo predictor oficial continua disponível como rota separada e
exige seu próprio ambiente e autorização explícita de checkpoints confiáveis. Ele não foi
usado como fallback oculto nesta continuação.

### 1.3 Reamostragem nnU-Net com convenções PyTorch

`TorchResampling.swift` acrescenta interpolação float32 com align_corners=False, nearest,
nearest-exact, separate-z e as duas políticas categóricas do código nnU-Net consultado.
A política baseada em argmax reproduz a quantização intermediária de scores em Float16;
a política de menor uso de memória reproduz a atribuição sequencial por limiar.

Os planos podem selecionar `backend="torch"`. Omissão desse campo preserva o backend spline
anterior; portanto, modelos já exportados não mudam silenciosamente de interpolador.
O tradutor reconhece `resample_torch_fornnunet` e valida seus argumentos aceitos.

Os testes encontraram uma diferença de arredondamento no cálculo das coordenadas, capaz de
mudar rótulos no limiar 0,5. Foi corrigida usando operação fused multiply-add em float32 no
cálculo half-pixel, e os casos categóricos passaram. A evidência é comparação a PyTorch em
casos sintéticos, não uma prova de equivalência bit a bit em todos os volumes/processadores.

### 1.4 Importação das tarefas históricas total e total_mr

`HistoricalTasks.swift` fornece as receitas abaixo a partir do snapshot histórico citado.
`tools/import_totalsegmentator_weights.py` localiza modelos locais, exige uma única versão
não ambígua de cada Dataset, valida classes/IDs/nomes/treinador/configuração, converte fold 0
e monta o bundle final. Não faz download ou gera pesos substitutos.

| Tarefa | Perfil | Dataset IDs | Espaçamento externo | Step fraction |
|---|---|---|---|---|
| total | standard | 291, 292, 293, 294, 295 | 1,5 mm | 0,8 |
| total | fast | 297 | 3 mm | 0,5 |
| total | fastest | 298 | 6 mm | 0,5 |
| total_mr | standard | 850, 851 | 1,5 mm | 0,5 |
| total_mr | fast | 852 | 3 mm | 0,5 |
| total_mr | fastest | 853 | 6 mm | 0,5 |

Todos esses perfis usam configuração 3d_fullres, orientação canônica e conversão externa
para int32. A opção **`--reference historical-b9e0de6` é obrigatória**. As receitas não são
o registro da distribuição 2.18.0 instalada pelo plugin. Tampouco implementam todas as flags,
opções de recorte e pós-processamento da API Python original.

Os IDs globais são remapeados pelos nomes anatômicos. Planos, classes, arquitetura e hashes
dos checkpoints são preservados em `provenance/`; `import.json` identifica receita e origem
e declara que a paridade anatômica não foi validada. Os arquivos de entrada não são alterados.

### 1.5 Integridade dos bundles

O preflight Swift e o verificador de composição agora conferem todos os artefatos declarados
no mapa SHA-256, inclusive arquivos de proveniência. Antes, o preflight concentrava-se em
grafo e pesos. A corrupção de um registro de conversão agora provoca erro antes da inferência.
Esses hashes provam correspondência ao manifesto, não autenticidade do modelo ou licença.

## 2. Testes executados

| Seleção | Quantidade |
|---|---:|
| Casos da etapa 0.3 reexecutados | 683 |
| Novos testes de reamostragem PyTorch | 82 |
| Novos testes de checkpoints e arquiteturas | 72 |
| Novos testes de receitas/importação histórica | 28 |
| **Total** | **865** |

O total contém **14 casos originais e 851 próprios**. Não foram acrescentados novos arquivos
originais nesta etapa. Nenhum teste original com falha foi transformado em skip para produzir
esse resultado. As contagens das execuções normal e limpa são repetições da mesma seleção,
não dois conjuntos distintos.

A reamostragem foi comparada com PyTorch usando canais, eixos anisotrópicos, aumentos/reduções,
dimensões degeneradas, convenções nearest e políticas de segmentação. Os testes de arquitetura
cobrem combinações de normalização/bias/dropout/ordem de ativação, encoders residuais, folds,
planos herdados/legados e rejeições de pesos/metadados incompatíveis.

Os seis perfis históricos foram exercitados com **fixtures de nomes e mapas completos, mas
redes pequenas e pesos sintéticos**, verificando combinação das partes e resultado voxel a
voxel contra a referência PyTorch. Isso testa a mecânica de importação/execução/remapeamento;
não testa a capacidade de segmentação dos modelos clínicos correspondentes aos Dataset IDs.

O teste de checkpoint com um objeto pickle não permitido foi rejeitado por weights_only,
sem criação do arquivo marcador. Não há fallback inseguro. Isso não constitui auditoria
completa contra arquivos hostis, deserialização maliciosa ou ataques de consumo de recursos.

### Comandos de validação

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 bash scripts/test.sh

swift build --scratch-path /mnt/data/ts-swift-04-clean -j 2
# A mesma seleção pytest foi executada com TS_SWIFT_BIN apontando para a build limpa.
```

A build limpa concluiu em 23,93 s no ambiente da sessão. A seleção pytest normal registrou
38,10 s e a limpa 38,61 s. São durações observadas de testes sintéticos, não estimativas de
inferência de exames ou desempenho em macOS.

## 3. Demonstração de checkpoint treinado sintético

`tools/validate_checkpoint_demo.py` gera uma pequena rede PlainConvUNet com 2.804 parâmetros,
executa três passos de Adam sobre dados aleatórios, salva um checkpoint .pth, converte-o
pela rota direta e executa a CLI Swift com **PATH=/nonexistent**.

| Resultado observado | Valor |
|---|---:|
| Nós do grafo convertido | 29 |
| Volume sintético | 8 × 8 × 8 |
| Erro absoluto máximo dos logits contra PyTorch | 9,5167266 × 10⁻⁷ |
| Voxels com rótulo diferente | 0 |
| Código de saída da CLI nativa | 0 |

A comparação dos logits usa a referência PyTorch adaptada; a saída NIfTI da CLI é lida com
nibabel real. Os resultados são novos, gerados nessa execução. Não são uma cópia de máscaras
esperadas de exames. **Esses pesos não são anatômicos e a demonstração não mede Dice clínico.**
Os checkpoints gerados durante a validação não são incluídos como modelos clínicos no ZIP.

Reprodução, com requisitos de teste instalados e um diretório de saída novo:

```bash
OMP_NUM_THREADS=1 python tools/validate_checkpoint_demo.py \
  --output-dir /tmp/novo-checkpoint-demo
```

## 4. Ambiente efetivamente validado

Linux x86_64, Swift **6.2.1**, build **debug**, Python **3.13.5**, torch **2.10.0+cpu**,
NumPy **2.3.5**, SciPy **1.17.0**, pytest **9.0.2**, safetensors **0.7.0**,
scikit-image **0.26.0**, nibabel **5.5.0.dev129+g1d7baa6d0**.

Não estavam instalados pydicom, nnunetv2 ou dynamic-network-architectures. Nibabel real foi
instalado a partir do artefato oficial já presente na conversa; sua proveniência de download
continua no histórico da etapa 0.3. O caminho CBLAS no Linux foi usado. O caminho condicional
Accelerate, macOS, Xcode, assinatura, Horos e OsiriX não foram executados.

A conectividade externa de pacotes/downloads no container não permitiu instalar o ambiente
oficial nem obter pesos anatômicos nesta sessão. Não se presume uma validação que dependeria
desses artefatos. Não foram enviados dados de pacientes ou modelos privados a serviços externos.

## 5. Uso com pesos locais compatíveis

```bash
cd TotalSegmentator-Swift
swift build -j 2
python -m pip install -r requirements-direct-export.txt
export TS_SWIFT_BIN="$PWD/.build/debug/ts-swift"

python tools/import_totalsegmentator_weights.py \
  --weights /caminho/para/diretorios_Dataset \
  --reference historical-b9e0de6 \
  --task total --profile fast \
  --output native_models/total_fast

.build/debug/ts-swift segment \
  -i input.nii.gz -o segmentation_nova.nii.gz --ml \
  --model native_models/total_fast --task total --fast --device cpu
```

O caminho de pesos é ilustrativo e precisa conter os diretórios Dataset correspondentes,
com planos, dataset e checkpoints compatíveis. O programa falha quando um modelo está ausente
ou seus metadados divergem; não executa a versão Python original. O guia completo está em
`docs/CHECKPOINT_CONVERSION.md`.

## 6. Aceite ainda pendente

O pedido integral continua não atendido: não há todos os módulos/flags portados, nem aprovação
da suíte original completa sobre uma versão equivalente. As principais pendências são execução
e comparação dos pesos anatômicos reais, corpus end-to-end original, demais tarefas/variantes,
integração do bridge e plugin, build/assinatura/validação macOS e aceite nos hosts.

Também continuam pendentes GPU/Metal/CoreML/CUDA, licenciamento/downloads, radiomics, registro,
previews e utilitários restantes. DICOM mantém as restrições da etapa 0.3: sem JPEG/JPEG-LS/
JPEG2000 ou enhanced/multiframe, e sem auditoria IOD externa completa/aceitação de scanners.

O loader seguro de checkpoints não é uma sandbox nem proteção completa contra esgotamento de
memória. Conversões com vários folds podem consumir memória significativa. As redes Swift
usam Double e não têm equivalência bit a bit geral demonstrada com nnU-Net/PyTorch.

## 7. Evidências incluídas

O diretório vigente é `validation/round4/`: full-tests.log/xml, clean-build.log, clean-tests.log/xml,
upstream-integrity.log, checkpoint-demo.json/log, checkpoint-demo-native-cli.log, results.json,
environment.json e capabilities.json. Logs com prefixo development registram falhas intermediárias
já corrigidas; não são o resultado final de aceite. round3/round2/previous e docs/history preservam
resultados antigos; não devem ser somados à validação atual.

O ZIP contém o código, adapters, testes Python, ferramentas, documentação e evidências. Não contém
.build, ambientes virtuais, SDKs proprietários ou pesos treinados anatômicos. MANIFEST.sha256 identifica
os arquivos distribuídos. Não houve escrita no repositório remoto.
