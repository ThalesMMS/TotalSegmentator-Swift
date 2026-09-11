# Matriz de migração — 0.3 experimental

Base histórica: `b9e0de67059799e93e63a9f09bbfd99a300312d9`. Não é uma porcentagem baseada em linhas.
A pasta histórica do repositório não equivale à distribuição 2.18.0 usada pelo plugin.

| Área original | Estado atual | Pendência material |
|---|---|---|
| `label_maps`, `map_to_binary` | Catálogos históricos preservados por hashes e adapters | Não reproduz automaticamente o registro instalado 2.18.0 |
| `cropping` | Crop/uncrop, margem física, preservação da affine; nibabel real testado | Sem preservação integral do header original |
| `postprocessing` | Componentes/morfologia/pele/filtragem; largest component e dependências de máscara no pipeline | Nem todas as receitas/flags de tarefas conectadas |
| `resampling`, `resample_nnunet` | Splines 0–5, nearest/half-pixel, separate-z e máscaras categóricas | Variantes torch/GPU e todas as assinaturas auxiliares não portadas |
| `alignment` | Orientação/permutação/inversão de volumes | Módulo/API completos não portados |
| NIfTI/headers | Leitura/escrita NIfTI-1, gzip, qform/sform e XML; nibabel real | NIfTI-2 e preservação completa de extensões/unidades/metadados |
| `serialization_utils` | Gzip/bytes/SHA-256 e conversão de representações | Pickle/blosc e restantes helpers não portados |
| `statistics` | Volume, média/mediana, exclusão de bordas, normalização de intensidade, sidecars | Radiomics e saída/semântica integral original |
| DICOM — entrada | CT/MR clássico Part 10, LE/BE/Deflate/RLE, SQs e ZIP nativos | JPEG/JPEG-LS/JPEG2000, enhanced/multiframe, LUTs, tilt/irregularidade |
| DICOM — saída | RTSTRUCT com XOR e BINARY SEG nativos; referências físicas e terminologia fornecida/local | Auditoria IOD completa, leitores independentes externos e aceitação em hosts |
| Brush ROIs | Projeção nativa RAW/manifest + um teste original adicional com nibabel real | Importação/atualização/reslice no host |
| Kernels da rede | Grafos 3D, convoluções/transpostas CBLAS, referência Swift, normas/ativações/pooling/residual | GPU/Metal/CoreML/CUDA, arquiteturas/operadores ainda não suportados |
| Inferência nnU-Net | Preparação, patches, TTA, ensemble, resampling de logits, restauração e partes | Checkpoints treinados reais, variantes de planos/operadores e paridade end-to-end |
| Dependências | Crop preliminar, máscara posterior e canais one-hot de cascata | Tradução automática das receitas originais, `previous_stage` no exportador automático |
| Seleção de tarefas | Registro offline exato tarefa/perfil e composição hash-locked | Catálogo instalado completo e seleção/conversão/download automática dos pesos |
| API/CLI | Subconjunto nativo funcional, mais ZIP/DICOM/registro/estatísticas | Todas as flags/semânticas originais, incluindo saídas derivadas/force_split |
| `config`, downloads | Manifestos, hashes, proveniência, restrições explícitas | Gestão completa de ambiente, downloads, licenciamento e telemetria |
| `custom_trainers` | Conversão offline de grafo de inferência | Treinamento/custom trainers não portados |
| `libs`, `map_to_total` | Funções isoladas | Módulos completos não portados |
| `registration` | Não portado | Registro de imagens |
| `preview`, `vtk_utils`, `excel` | Não portados | Previews/VTK/planilhas |
| `python_bridge` e plugin | Adapters standalone, sem substituir o bridge existente | Integração nativa, build macOS, assinatura, Horos/OsiriX |

## Evidência e aceite

683 casos na seleção final: 14 originais e 669 próprios. Quatro arquivos originais verificados por hash,
sem alterar assertions. Um teste próprio antigo de formato não suportado foi atualizado porque DICOM
passou a ser suportado. Nenhuma falha da suíte original foi transformada em skip para alegar conclusão.
Os testes antigos acoplados aos mocks internos de `rt_utils` não foram certificados como passando no writer Swift.

A build normal e a limpa foram em Linux x86_64 / Swift 6.2.1 / debug. nibabel real foi instalado e usado;
pydicom/nnunetv2 não. A seleção inteira não equivale ao corpus clínico original ou à suíte completa.
Não foram executados pesos treinados reais, Dice clínico, importação no host nem aprovação de uso assistencial.
Os limites de formatos e parsers são deliberados; esta biblioteca não passou por auditoria de arquivos hostis.
