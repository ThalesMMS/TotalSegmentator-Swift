# Matriz de migração — snapshot b9e0de67059799e93e63a9f09bbfd99a300312d9

Esta matriz separa o que foi escrito do que foi efetivamente validado. Não representa percentuais de conclusão derivados de linhas de código.

| Módulo original | Destino / implementação | Situação e lacunas |
|---|---|---|
| `label_maps/*`, `map_to_binary.py` | `LabelCatalog.swift`, `Resources/labels.json`, adapters | Dados dos oito exports passam nos SHA-256 tipados originais; aliases relevantes preservados |
| `cropping.py` | `Cropping.swift`, `Tensor.swift`, `Geometry.swift`, adapter | Bounding box, recortes e uncrop; testes sintéticos. Interop completa com nibabel real não executada aqui |
| `postprocessing.py` | `Morphology.swift`, adapter | Maior componente, intervalos `(lower, upper]`, multilabel, morfologia e pele. Mensagens debug/progress não reproduzidas integralmente |
| `resampling.py` | `Resampling.swift`, adapter | CPU splines 0–5 `nearest`, mudanças de espaçamento/affine. CUDA/MPS são apenas contratos de seleção mockados; não há kernels GPU |
| `resample_nnunet.py` | — | NÃO PORTADO: separate-z, lógica anisotrópica e interpolação por classes |
| `alignment.py` | `Geometry.swift` | Núcleo de orientação implementado; módulo Python de compatibilidade não incluído |
| `nifti_ext_header.py` | `NIfTI.swift` | XML de labels básico nativo. Não há adaptação integral do módulo Python nem preservação de todas as extensões/campos de header |
| `serialization_utils.py` | `BinaryIO.swift`, `NIfTI.swift` | Leitura/escrita binária e gzip; pickle/blosc, encoder recursivo e todos os helpers Python NÃO PORTADOS |
| `statistics.py` | `Statistics.swift`, adapter | Volume e média/mediana; testes do caminho int16. Casos patológicos de normalização diferem: imagens constantes são rejeitadas |
| `statistics.py` — radiomics | — | NÃO PORTADO: PyRadiomics, features geométricas/texturais |
| `dicom_io.py` — projeção | `ROIProjection.swift`, adapter | Geometria de planos RAS/LPS, brush masks RAW e manifesto; fixture numérica equivalente ao cenário axial/sagital/coronal original |
| `dicom_io.py` — formatos clínicos | — | NÃO PORTADO: decodificação DICOM, DICOM→NIfTI e RTSTRUCT. DICOM SEG não implementado |
| `nnunet.py` | `NeuralKernels.swift`, `GraphModel.swift`, `SlidingWindow.swift` | Executor de grafo congelado e patches. NÃO é port completo de nnUNetPredictor nem de toda a orquestração original |
| `python_api.py` | adapter com erro explícito; API adicional `predict_preprocessed` | `totalsegmentator(...)` NÃO IMPLEMENTADO. A nova API inferior não substitui a API original |
| `custom_trainers.py` | — | NÃO PORTADO: treinamento/custom trainers |
| `config.py` | — | NÃO PORTADO: configuração, política completa de pesos/licenças, ambiente e telemetria |
| `download_pretrained_weights.py` | — | NÃO PORTADO; nenhum peso real foi obtido/convertido nesta sessão |
| `libs.py` | — | NÃO PORTADO integralmente: downloads/utilitários/task management |
| `map_to_total.py` | — | NÃO PORTADO |
| `registration.py` | — | NÃO PORTADO |
| `preview.py`, `vtk_utils.py` | — | NÃO PORTADO |
| `excel.py` | — | NÃO PORTADO |
| `bin/*` | validação de dispositivo e CLI RPC nova | CLI TotalSegmentator completa NÃO PORTADA. O shim bloqueia uso silencioso do executável Python anterior |
| `python_bridge/` do plugin | novos adapters isolados | Bridge existente não substituído; os novos adapters servem aos testes e ao núcleo implementado |
| Plugin Swift/Objective-C e recursos | — | Não alterados, não compilados, não integrados ao novo pacote |

## Ausências que impedem a aceitação do pedido completo

O teste de aceitação solicitado é executar a suíte original sobre resultados recém-gerados pela implementação Swift. Nesta entrega faltam etapas essenciais para isso, sobretudo a orquestração `python_api`/nnU-Net, o preprocessing de cada modelo, a ingestão/exportação DICOM e a integração no plugin. A pequena rede do teste não utiliza pesos do TotalSegmentator.

Não se pode concluir equivalência clínica a partir dos testes de kernels, dos hashes dos catálogos ou dos testes de seleção de backend. Também não se deve usar uma predição antiga como se tivesse sido gerada por este backend.

## Limitações técnicas deliberadamente explícitas

O tensor genérico usa Double e cópias por valor; o objetivo é auditar a semântica, não obter throughput de produção. O RPC usa base64 e pode multiplicar o pico de memória para imagens grandes. Não existe pool de workers, cache persistente de redes entre requisições do adapter ou backend Metal/CoreML.

NIfTI-1 usa suporte escalar limitado aos tipos implementados. Leitura de qform existe, mas a suíte diferencial atual concentra-se em sform; o tratamento integral de headers/extensões e o corpus real de geometria do plugin não foram certificados.

O grafo de rede aceita somente os operadores explicitamente implementados. O exportador falha para redes com operadores desconhecidos, control flow dependente de dados, múltiplos inputs e outros contratos não suportados. Gaussian blending é uma implementação de referência; equivalência bit a bit com as otimizações/precisões do nnU-Net não foi demonstrada.

O backend é local e destinado a entradas confiáveis de desenvolvimento. Não foi auditado como parser de arquivos hostis, serviço de rede ou componente médico de produção.

## Referência histórica versus runtime instalado

**A pasta `totalsegmentator/` da raiz é um backend histórico de referência. O plugin não executa essa pasta: ele instala e executa a distribuição TotalSegmentator 2.18.0 fixada pelos manifests do ambiente.** Essa distinção está documentada em `BACKEND_UPGRADE_2_18_0.md` no commit de referência. Portanto, mesmo uma tradução integral da pasta raiz não substituiria automaticamente o runtime instalado. A integração no plugin e a paridade com a distribuição 2.18.0 precisam ser tratadas separadamente.

Os **45 mapas de classes** desta entrega são os dados da pasta histórica, validados pelos testes dessa pasta. Não devem ser confundidos com as **45 tarefas expostas pelo plugin atualizado**: o mesmo número não prova que os registros ou os modelos sejam equivalentes.

