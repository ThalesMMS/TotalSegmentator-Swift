# Matriz de migração — continuação 0.2

Base histórica: `b9e0de67059799e93e63a9f09bbfd99a300312d9`.
A matriz descreve funcionalidades, não porcentagens calculadas a partir de linhas de código.

| Módulo / função original | Implementação atual | Limitações restantes |
|---|---|---|
| `label_maps/*`, `map_to_binary.py` | LabelCatalog + dados históricos + adapters | Oito exports preservados por hashes; não representam automaticamente o registro de tarefas instalado 2.18.0 |
| `cropping.py` | Cropping, Tensor, Geometry + adapters | Núcleo e testes sintéticos; sem toda a interoperabilidade real de header/nibabel |
| `postprocessing.py` | Morphology + adapters | Componentes, intervalos, multilabel, morfologia, pele; nem todos os pipelines de tarefas estão conectados |
| `resampling.py` | Resampling + adapters | Splines 0–5, zoom legacy, half-grid adicional; somente CPU |
| `resample_nnunet.py` | **Novo NNUNetResampling** | Separate-z e reamostragem por classe; nem todos os helpers/imports ou backends otimizados foram portados |
| `alignment.py` | Geometry | Núcleo de orientação; módulo Python completo ausente |
| `nifti_ext_header.py` | **Adapter novo + XML nativo** | Labels/CDATA e arquivos; não preserva todos os campos/extensões, cores simplificadas; nibabel real não testado |
| `serialization_utils.py` | BinaryIO, NIfTI, SHA256 | Gzip e I/O; pickle/blosc e demais encoders ausentes |
| `statistics.py` | Statistics + adapter + **pipeline/sidecars** | Volume, média/mediana; radiomics ausente; normalização de intensidades da API ainda não conectada |
| `dicom_io.py` — projeção | ROIProjection + adapter | Brush RAW/manifest; não integrado no host |
| `dicom_io.py` — entrada | **Novos DICOMFile/DICOMSeries + adapter** | Subconjunto clássico CT/MR Part 10 LE não comprimido; sem enhanced, compression, ZIP, undefined-length SQ ou geometrias irregulares/tilt |
| `dicom_io.py` — saída | — | RTSTRUCT/DICOM SEG não implementados |
| `nnunet.py` | GraphModel, NeuralKernels, SlidingWindow e **Preprocessing/Pipeline** | Bundle exportado executável; não é implementação integral de nnUNetPredictor ou nnUNet_predict_image; sem pesos reais validados |
| `python_api.py` | **API histórica-shaped funcional no subconjunto** | Requer bundle explícito e CPU; flags ausentes falham; sem registro/seleção automática completa de tarefas |
| `bin/TotalSegmentator.py` | **Shim para nova CLI nativa segment** | Subconjunto de flags, no-overwrite e sidecars próprios; não é CLI original integral |
| `custom_trainers.py` | Conversão offline de grafo congelado | Treinamento/custom trainers não portados |
| `config.py` | TaskBundle/proveniência limitados | Licenciamento, download de pesos, configuração/telemetria completa e gestão de ambiente não portados |
| `download_pretrained_weights.py` | — | Nenhum download/conversão de pesos reais foi realizado |
| `libs.py`, `map_to_total.py` | Funcionalidades isoladas no pipeline | Não portados integralmente |
| `registration.py` | — | Não portado |
| `preview.py`, `vtk_utils.py` | — | Não portados |
| `excel.py` | — | Não portado |
| `python_bridge/` e plugin Swift/Objective-C | Adapters standalone novos | Bridge do plugin não substituído; sem build, assinatura ou validação em Horos/OsiriX |

## Aceite ainda pendente

O pipeline agora produz predições novas sem Python com modelos sintéticos/exportados compatíveis.
Isso remove um bloqueio da etapa anterior, mas não conclui a aceitação pedida: faltam pesos reais,
configurações completas de tarefas/crop/cascade, variantes de formatos, funcionalidades adicionais,
paridade com a distribuição instalada e a execução de todos os testes originais no corpus clínico.

Há 414 casos aprovados nesta seleção, sendo apenas 13 originais. Testes próprios não substituem a suíte original.
Os três arquivos originais foram mantidos byte a byte. Não foram removidas assertions, diminuídas tolerâncias
ou transformadas falhas em skips para certificar uma tarefa não implementada.

## Validação e portabilidade

A build atual foi em debug, Linux x86_64 / Swift 6.2.1. Os registros de release em `validation/previous`
são históricos da etapa anterior, não validação release da continuação. macOS 14 declarado no manifest
não equivale a uma compilação no macOS. O runtime atual é CPU Double, sem benchmark de volumes grandes.
DICOM foi testado com fixtures binárias independentes; a API NIfTI foi testada com objetos de teste,
porque nibabel/pydicom/nnunetv2 não estavam instalados. Não há validação com scanners ou modelos clínicos.

NIfTI, DICOM, XML e safetensors não foram auditados como fronteira para dados hostis.
A restauração preserva a affine do volume lógico; a escrita NIfTI-1 usa campos float32 e não preserva
integralmente os headers originais. Não usar este pacote como componente assistencial validado.
