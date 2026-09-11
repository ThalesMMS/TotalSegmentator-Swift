# Relatório de continuação — TotalSegmentator em Swift

**Data:** 10 de setembro de 2026.  
**Estado:** pipeline nativo funcional para bundles explicitamente exportados; migração integral ainda não concluída.  
**Base:** pacote parcial enviado pelo usuário, com referência histórica ao commit
`b9e0de67059799e93e63a9f09bbfd99a300312d9` de `ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev`.

## 1. Resultado desta etapa

A entrega anterior possuía kernels e um executor de redes, mas a função `totalsegmentator(...)`
falhava incondicionalmente. Nesta continuação foi implementado o encadeamento nativo:
entrada de volume, preparação por plano, execução dos modelos, restauração geométrica,
combinação das partes, filtragem das classes e escrita das saídas.

**Agora é possível executar uma segmentação NIfTI→NIfTI ou DICOM clássico suportado→NIfTI,
com um bundle de rede compatível, sem iniciar Python no runtime.** A demonstração incluída
contém uma rede artificial com pesos manuais; não é o TotalSegmentator treinado.

A API Python original-shaped passa a chamar esse fluxo quando recebe um bundle explícito e
opções suportadas. O resultado não é obtido pelo backend Python anterior. O erro explícito
continua para funções ausentes, pesos/bundles não configurados, formatos não suportados e
solicitações GPU. A biblioteca Swift é utilizável diretamente ou pelo executável local `ts-swift`.

**Não foi atendido ainda o aceite integral de fazer toda a suíte original passar sobre
predições novas com os pesos reais do TotalSegmentator.** Não foram criados commits, branches,
pull requests, alterações remotas, workflows CI ou bundles instaláveis do plugin.

## 2. Implementação adicionada

| Área | Implementação nesta continuação |
|---|---|
| Preparação | `Preprocessing.swift`: XYZ→ZYX, transpose do plano, máscara não nula, preenchimento de cavidades, recorte, normalização por canal e rastreamento de geometria |
| Normalização | CT usando estatísticas de treinamento, Z-score com/sem máscara, identidade, 0–1 e RGB/255 |
| Reamostragem nnU-Net | `NNUNetResampling.swift`: half-pixel, separate-z, critério anisotrópico, interpolação por classe e reamostragem de logits antes de argmax |
| Orquestração | `SegmentationPipeline.swift`: modelo/fold, patches, TTA, restauração, classes globais, partes, ROI subset e estatísticas |
| Contrato de modelos | `TaskBundle.swift`: manifesto versionado, validação de mapas/perfis/caminhos, hashes de arquivos carregados e bloqueio de tarefas restritas |
| Saídas | `SegmentationOutput.swift`: NIfTI multilabel ou máscaras individuais, staging/no-overwrite, proveniência e sidecar de estatísticas |
| CLI/RPC | `SegmentationCLI.swift` e `PipelineRPC.swift`: leitura de arquivos, diretórios DICOM e múltiplos canais; execução nativa |
| Integridade | `SHA256.swift`: implementação nativa testada contra hashlib; identificação do manifesto/artefatos |
| DICOM | `DICOMFile.swift`/`DICOMSeries.swift`: subconjunto estrito clássico CT/MR, Part 10 LE não comprimido, pixels signed/unsigned, rescale e ordenação física |
| Conversão offline | `tools/nnunet_plan.py` e `tools/export_nnunet_bundle.py`: tradução de metadados suportados, exportação de folds, hashes e proveniência |
| Adapters | API principal, CLI, separate-z, DICOM→NIfTI, XML de labels e NIfTI multilabel encaminhados ao Swift |

A árvore `Sources/` contém **27 arquivos Swift e 2.703 linhas**, contra 17 arquivos e 1.655
linhas na entrega anterior. Esses valores excluem `Package.swift` e dados JSON. A diferença
líquida de linhas não é uma estimativa percentual de conclusão funcional.

Todos os testes permanecem em Python. Nenhum dos três arquivos originais incluídos foi alterado;
nenhuma assertion original foi enfraquecida e não há encaminhamento do cálculo ao código Python
original para fazer uma operação não portada passar.

## 3. Validação executada

Comando final de regressão:

```bash
OMP_NUM_THREADS=1 bash scripts/test.sh
```

Uma segunda compilação em diretório de build vazio também foi concluída, e o binário dessa
build limpa passou nos mesmos 414 casos (`clean-build.log`, `clean-tests.log`, `clean-pytest-junit.xml`).

Resultado: **414 passed**, **zero falhas, zero erros e zero skips** na seleção executada.

| Grupo | Casos aprovados |
|---|---:|
| Originais: dispositivos | 2 |
| Originais: mapas e compatibilidade de exports | 5 |
| Originais: seleção de backend, com mocks | 6 |
| Próprios da etapa anterior: kernels, redes e adapters | 159 |
| Novos: preparação, pipeline, orientações e arquivos | 108 |
| Novos: exportador, API, SHA-256, XML e adapters | 57 |
| Novos: pipeline U-Net diferencial, labels, múltiplos canais e estatísticas | 17 |
| Novos: DICOM sintético | 60 |
| **Total** | **414** |

São **13 testes originais + 401 testes próprios**. A continuação acrescentou **242 casos**
aos 172 da etapa anterior. O número 414 **não** é o tamanho nem a aprovação da suíte
completa do repositório original.

### Evidências específicas

Foram testadas as **48 combinações de permutação/inversão dos eixos** em inferência com
restauração exata da máscara e affine lógica. Também foram executadas seis configurações
de uma **U-Net 3D sintética completa**, com recorte, normalização CT, interpolação,
patches/espelhamento e restauração; suas máscaras coincidiram exatamente com uma referência
independente PyTorch/SciPy/scikit-image nos casos testados.

O teste já existente de logits da pequena U-Net registrou nesta sessão erro absoluto máximo
**`2.93718894e-07`** contra PyTorch. É um resultado desse modelo/caso sintético, não uma medida
de segmentação clínica ou dos pesos reais do TotalSegmentator.

Houve inferência file-to-file NIfTI e DICOM com `PATH=/nonexistent`: o processo nativo não
precisou localizar Python, ferramentas DICOM externas ou uma instalação de TotalSegmentator.
O modelo usado nesses testes foi artificial, de modo deliberado e identificado.

Os testes do exportador exercitaram pesos/estado PyTorch reais, múltiplos folds, tradução de
planos e rejeições, usando **um objeto de teste com a interface do predictor**. Não houve
nnunetv2 instalado, inicialização oficial a partir de checkpoint treinado, conversão de um
modelo TotalSegmentator real ou inferência de referência original sobre pacientes.

A adaptação a `Nifti1Image` foi testada com objetos simulados. **Nibabel não estava instalado**;
não se apresenta essa simulação como interoperabilidade real com nibabel. Os testes de
arquivos NIfTI usam leitores/bytes independentes com struct/gzip/NumPy. Os 60 testes DICOM
usam fixtures binários construídos independentemente; não pydicom nem arquivos de scanners.

Os seis casos originais com mocks CUDA/MPS são testes de contrato do adapter, não evidência
GPU. O caso original que mede a árvore completa não é contado numa árvore standalone com
diretórios ausentes; uma verificação própria cobre os fontes realmente entregues.

### Integridade dos testes originais

| Arquivo | Git blob SHA-1 conferido |
|---|---|
| `test_device_type.py` | `70e1779ce2db3ee75225c9a858f7c65d97661c9e` |
| `test_map_to_binary.py` | `68905cb0cb904e7b29b9866e8ba1e8266679fede` |
| `test_resampling_backend_selection.py` | `7f53759d64643d2a0ce0a232ea25085b7adafa0b` |

O log inclui a verificação `UNCHANGED` para os três arquivos. O runner para checkout completo
exige que o shim CLI nativo seja executável e esteja antes da CLI original no PATH; também
verifica importações do backend original. O runner não foi usado para certificar a suíte
completa do repositório nesta sessão.

## 4. Escopo DICOM

Foram implementados CT Image Storage e MR Image Storage **clássicos**, single-frame,
Part 10, Explicit/Implicit VR Little Endian, pixels monocromáticos nativos 8/16 bits,
tratamento de BitsStored/HighBit/PixelRepresentation e slope/intercept por slice.
São exigidos ao menos dois planos e uma série/estudo/frame coerentes. A ordenação usa
posição/orientação física, não nomes ou InstanceNumber. PixelSpacing linha/coluna é
aplicado aos eixos corretos e LPS é convertido para RAS.

Compressed/deflated/big endian, enhanced/multiframe, ZIP, sem Part 10, mosaicos/localizadores,
LUTs não lineares, real-world mapping, undefined-length sequences e geometrias irregulares
ou inclinadas/sheared são recusados. Há limites explícitos de tamanho e dimensão, mas o
parser não foi auditado como barreira para arquivos hostis. Não há promessa de aceitar
qualquer exame CT/MR real.

A consistência geométrica não certifica completude da aquisição. Remoções periódicas de
slices que mantenham espaçamento uniforme, por exemplo, não podem ser reconhecidas apenas
pela lista recebida. O sidecar armazena UIDs de fonte, não PatientName; isso **não** o torna
necessariamente anônimo.

## 5. O que continua pendente

A aprovação integral depende de configurar/converter os **pesos reais**, executar as tarefas
nas variantes corretas e obter novas predições no corpus original, incluindo os limiares
Dice exigidos. Ainda faltam registro/seleção automática completos de tarefas, coarse crop,
body/cascade, variantes robust/force-split, opções não conectadas, download/gestão de pesos,
autorização de licenças e compatibilidade de todas as interfaces/importações Python.

RTSTRUCT, DICOM SEG, formas DICOM não suportadas, PyRadiomics, registro, previews/VTK,
ferramentas adicionais e treinamento não estão concluídos. O bridge do plugin não foi
substituído. Não foram compilados, assinados, instalados ou testados bundles em Horos/OsiriX.
Não houve validação da distribuição instalada TotalSegmentator 2.18.0 nem do ambiente
Python 3.11/3.12 do plugin.

A raiz histórica e o backend instalado são distintos, conforme a documentação do repositório.
Os catálogos históricos preservados não garantem paridade com o catálogo/runtime instalado.
Veja `docs/MIGRATION_MATRIX.md` para a situação por módulo.

## 6. Limitações de runtime e saída

O executor é CPU serial de referência, com preparação float32 e kernels/acumuladores Double.
Não há backend Metal/MPS/CUDA/CoreML, teste de throughput em volumes clínicos grandes ou
previsão de tempo de inferência. JSON/base64, tensors e pesos podem elevar muito o pico
de memória. O adapter lança um processo novo por chamada; ele não é um serviço persistente
com cache de redes.

O pipeline recusa sobrescrita, escreve em staging e tenta reverter publicações em erros
normais. A publicação de vários sidecars **não** é uma transação atômica contra encerramento
abrupto. NIfTI-1 não preserva integralmente headers/extensões; os campos de affine em disco
usam precisão float32. O XML de labels é básico e não reproduz toda a apresentação de cores
histórica. Nomeação de sidecars difere de alguns caminhos originais.

Os hashes são verificados contra o manifesto, não contra uma autoridade ou assinatura.
Bundles marcados como restritos são recusados. Uma exportação bem-sucedida não comprova
que o usuário possui licença nem que o modelo seja clinicamente equivalente.

## 7. Ambiente e reprodução

Build atual: **debug, Swift 6.2.1, Linux x86_64, Swift language mode 5**.
Não houve build macOS nesta continuação. Evidências release em `validation/previous/`
pertencem ao pacote anterior e não devem ser usadas como validação desta versão.

Python 3.13.5; NumPy 2.3.5; SciPy 1.17.0; pytest 9.0.2; PyTorch 2.10.0+cpu;
safetensors 0.7.0; scikit-image 0.26.0. Nibabel, pydicom e nnunetv2 ausentes.
Tentativas de obter dependências adicionais foram bloqueadas pela rede; não foram
substituídas por alegações de validação real.

```bash
cd TotalSegmentator-Swift
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tests.txt
OMP_NUM_THREADS=1 bash scripts/test.sh
bash scripts/run_demo.sh
```

A demonstração precisa apenas de Swift/zlib; a instalação Python é necessária para rodar
os testes e os adapters. A documentação de modelos está em `docs/MODEL_BUNDLE.md`.
As fontes normativas e técnicas consultadas estão em `docs/SOURCES.md`.

O ZIP não contém `.build`, binários Linux, ambientes virtuais, frameworks proprietários,
pesos treinados TotalSegmentator ou dados clínicos. Contém um pequeno modelo **artificial**
identificado em `examples/synthetic/`, necessário para a demonstração sem dependências Python.

## 8. Arquivos de evidência

- `validation/final-tests.log`: build, hashes originais e regressão atual.
- `validation/pytest-junit.xml`: casos e contagens da execução atual.
- `validation/results.json` e `environment.txt`: ambiente e limitações estruturadas.
- `validation/pipeline-reference.log`, `dicom-tests.log`, `export-api.log`: validações focadas.
- `validation/demo.log`: execução nativa da demonstração fornecida.
- `validation/previous/`: evidências históricas da entrega anterior.
- `MANIFEST.sha256`: integridade dos arquivos distribuídos nesta continuação.

**Conclusão:** foi removido o bloqueio de orquestração e acrescentada entrada DICOM limitada,
com pipeline nativo executável, adapters funcionais e 414 casos aprovados nesta seleção.
Ainda não há substituto integral validado do TotalSegmentator, dos seus modelos clínicos
ou do plugin OsiriX/Horos.
