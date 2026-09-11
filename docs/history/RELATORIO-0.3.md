# TotalSegmentator Swift — relatório da etapa 0.3

**Data:** 10 de setembro de 2026  
**Estado:** implementação parcial experimental; código compilado e seleção de testes executada.  
**Base recebida:** `TotalSegmentator-Swift-continuacao(1).zip` (etapa 0.2).  
**Repositório de referência:** `ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev`  
**Snapshot de referência:** `b9e0de67059799e93e63a9f09bbfd99a300312d9`

## 1. Resultado e fronteira do aceite

Esta continuação conecta saída DICOM nativa, entrada DICOM comprimida nos formatos descritos abaixo, entrada ZIP, registro offline de modelos, composição de partes e dependências de inferência. Também introduz convoluções via BLAS e testes de interoperabilidade com **nibabel real**.

O pacote contém **40 arquivos Swift e 4.053 linhas em `Sources/`**, contra 27 arquivos e 2.703 linhas na base recebida. São 13 arquivos Swift novos e crescimento líquido de 1.350 linhas; essas contagens excluem `Package.swift` e os catálogos JSON. Quantidade de linhas não mede porcentagem de migração concluída.

A seleção final tem **683 casos aprovados: 14 originais inalterados e 669 próprios**, sem falhas, erros ou skips. A base tinha 414 casos. Os 269 casos adicionais correspondem a **1 original e 268 novos próprios**. Foram executadas a seleção completa na build de trabalho, a mesma seleção numa build limpa independente e uma execução final antes do empacotamento.

**O pedido integral ainda não está concluído.** Não foram obtidos ou executados pesos treinados do TotalSegmentator. Não foi aprovada a suíte original completa, não foi validado Dice com exames de referência e não foi substituído o bridge do plugin. Nenhuma build macOS ou execução em Horos/OsiriX foi realizada. Não houve alteração, commit, push ou pull request no repositório remoto.

O runtime de segmentação não interpreta Python nem usa o backend Python original como fallback. zlib e BLAS são dependências nativas. Python permanece nos testes, nos adapters de tipos/transporte e nas ferramentas offline de exportação e montagem dos bundles.

## 2. Alterações implementadas

### 2.1. Exportação RTSTRUCT e DICOM SEG

Foi implementado um escritor DICOM Part 10, Explicit VR Little Endian, incluindo sequências, comprimentos, padding e geração de UIDs. A exportação parte de uma máscara discreta e da série DICOM de referência, com conferência de identidade e do grid físico. Permutações e inversões de eixos equivalentes são aceitas; deslocamentos, inconsistências de espaçamento, resampling implícito e identidades incompatíveis são recusados.

**RTSTRUCT:** gera contornos nas bordas de meio voxel, transforma-os para coordenadas físicas LPS e referencia as imagens de origem. Utiliza `CLOSEDPLANAR_XOR`, preservando cavidades e componentes separadas, e marca o objeto como `UNAPPROVED`. A extração de contornos foi confrontada com rasterização independente, incluindo os 512 padrões binários possíveis de uma matriz 3×3, contados como uma família de teste, não como 512 casos pytest.

**DICOM SEG:** gera segmentação binária de 1 bit, descritores de segmentos, grupos funcionais compartilhados/por frame, dimensões e referências às imagens. Os bits são empacotados continuamente, LSB-first, sem padding artificial entre frames. São preservados nomes e códigos fornecidos. Quando faltam códigos anatômicos, a implementação declara códigos locais `99TSSWIFT`, sem inventar códigos padronizados.

A CLI `export-dicom` exporta uma segmentação existente. A CLI `segment` e a API adaptada podem produzir RTSTRUCT/SEG diretamente após inferência. Saídas existentes não são sobrescritas. Não se exporta objeto DICOM de foreground vazio.

**Limite de evidência:** foram usados decodificadores Python independentes baseados em `struct`, conferências de atributos, referências, bits e rasterização. Não houve validação com pydicom, dciodvfy ou aplicativo receptor. Isso não constitui auditoria integral dos IODs nem aceitação clínica.

### 2.2. Leitura DICOM e ZIP

A leitura de CT/MR clássicos single-frame foi ampliada para cinco transfer syntaxes: Implicit VR Little Endian, Explicit VR Little Endian, Explicit VR Big Endian, Deflated Explicit VR Little Endian e RLE Lossless. Inclui pixels monocromáticos de 8/16 bits, signed/unsigned, slope/intercept, ordenação física e tratamento delimitado de sequências. Atributos internos de sequências não substituem a geometria de nível superior.

A descompressão RLE implementa os planos de bytes e PackBits. A descompressão Deflate usa o fluxo bruto apropriado, com limite de expansão. A seleção exige uma única série com pelo menos dois planos e geometria ortogonal uniforme.

ZIP é lido nativamente: ZIP32 de disco único, métodos Stored/Deflate, nomes ASCII ou UTF-8 sinalizado. São conferidos cabeçalhos locais/centrais, CRC, tamanhos, descritores e ausência de sobreposição. Traversal, links, arquivos especiais, aliases de arquivos, criptografia e ZIP64 são recusados. A expansão usa diretório privado removido após o processamento. Limites atuais: 1 GiB para o ZIP, 512 MiB por entrada, 4 GiB expandidos e 10.000 entradas.

**Continuam sem suporte:** JPEG, JPEG-LS, JPEG2000, enhanced/multiframe, datasets sem Part 10, mosaicos/scouts, modalidade LUT/real-world-value mapping, espaçamento irregular e gantry tilt/shear. Não houve corpus real de scanners. A validação geométrica não identifica todas as formas de perda periódica uniforme de cortes. Os parsers não passaram por auditoria de segurança para arquivos hostis.

### 2.3. Registro offline e dependências de modelos

O registro associa exatamente tarefa, perfil e caminho relativo a um manifesto verificado por SHA-256. Não há substituição silenciosa de perfil/modelo, download automático ou descoberta por simples semelhança de nomes.

Bundles podem declarar modelos preliminares para **recorte**, **máscara posterior** e **canais de cascata**. O Swift valida referências, hashes, labels, ciclos, profundidade e restrições antes dos kernels. Recortes e restauração mantêm a geometria; margens físicas são convertidas explicitamente. Canais de cascata são gerados a partir de labels discretos e acrescentados após normalização dos canais de imagem.

`tools/compose_task_bundle.py` monta partes já exportadas, confere a compatibilidade de preparação, remapeia IDs sem renomear a anatomia e incorpora dependências verificadas. Folds de uma mesma parte são combinados em logits. Partes diferentes seguem a ordem declarada; foreground posterior resolve conflitos. `tools/build_model_registry.py` cria o índice offline correspondente.

A operação `validate_bundle` verifica estrutura e integridade; não executa a rede, não comprova paridade e não concede licença. A execução de modelos restritos continua recusada. Não foi implementada uma validação de licença equivalente à do fornecedor.

**Importante:** a composição é explícita. Não foram traduzidas automaticamente todas as receitas de tarefas da distribuição 2.18.0, e o exportador não converte automaticamente `previous_stage`. Nenhuma dessas ferramentas elimina a necessidade de obter pesos legítimos, exportá-los e comparar as predições reais.

### 2.4. Convoluções via BLAS

Convoluções normais e transpostas passaram a usar im2col em tiles e GEMM, com suporte testado a grupos, dilation, padding, batches e sobras de tiles. O kernel escalar anterior foi preservado como referência. A variável `TS_SWIFT_CONVOLUTION_BACKEND` seleciona `blas` ou `reference`.

No Linux, o código usa CBLAS; o caminho condicional macOS usa Accelerate. **Apenas o caminho Linux foi compilado/executado.** Não foi implementada aceleração Metal, MPS, CoreML ou CUDA. Os kernels atuais usam Double e não foram dimensionados em volumes clínicos grandes.

Num microbenchmark sintético de uma Conv3D, entrada `[1,8,16,16,16]`, 16 canais de saída, kernel 3³ e três repetições, as medianas foram **0,957 s no escalar e 0,353 s via CBLAS**, razão **2,71×**. O erro absoluto máximo da versão BLAS contra PyTorch Double foi `1,11 × 10⁻¹⁵`. Os tempos incluem processo, carregamento do grafo e transporte, mas não a codificação/decodificação Python. São medições Linux/debug, **não** uma estimativa de velocidade do TotalSegmentator, de um exame completo ou de um Mac.

### 2.5. Interoperabilidade NIfTI com nibabel real

Foi instalado o nibabel real, versão de desenvolvimento `5.5.0.dev129+g1d7baa6d0`, a partir de um artefato oficial do projeto, com hashes conferidos. Foram acrescentados 55 testes de interoperabilidade.

Esses testes revelaram uma falha que os objetos simulados não detectavam: espaçamentos retornados pelo nibabel como `numpy.float32` não eram aceitos pelo serializador JSON do adapter. O transporte agora converte representações NumPy e caminhos para tipos serializáveis, sem transferir os algoritmos de processamento de volta para Python.

Os testes anteriores que usam objetos simulados continuam identificados como tais. A instalação do nibabel não transforma retroativamente esses testes em testes com biblioteca real.

## 3. Testes, integridade e evidências

| Seleção | Casos |
|---|---:|
| Base anterior, repetida nesta versão | 414 |
| Novos testes BLAS | 19 |
| Novos testes de composição | 18 |
| Novos testes de exportação DICOM | 34 |
| Novos testes de transfer syntax DICOM | 61 |
| Novos testes de ZIP | 39 |
| Novos testes com nibabel real | 55 |
| Novos testes de dependências/registro/pipeline | 42 |
| Teste original adicional de projeção de ROIs | 1 |
| **Total** | **683** |

Os 14 casos originais são: dois de dispositivo; cinco de compatibilidade de catálogos; seis de seleção de backend com mocks; um de projeção volumétrica de ROIs, este agora executado com nibabel real. Os testes com mocks CUDA/MPS não comprovam GPU real.

Os quatro arquivos originais incluídos são preservados byte a byte; `tools/verify_upstream_copies.py` verifica suas identidades contra `validation/upstream-blobs.json`. O teste original de tamanho da árvore inteira não é contado sobre diretórios ausentes no pacote standalone. Testes originais que exigem internamente `rt_utils` não foram apresentados como aprovados mediante o novo exportador.

Um teste **próprio** anterior foi atualizado: a opção `output_type='dicom'`, antes recusada, passou a ser suportada como RTSTRUCT; seu teste de formato inválido agora usa `unsupported-format`. Não houve alteração de assertions dos quatro arquivos originais.

A pequena U-Net 3D sintética continua apresentando erro absoluto máximo de logits de `3,84346372 × 10⁻⁷` contra PyTorch float32. Não se trata de uma rede clínica treinada.

Evidências principais:

- `validation/round3/clean-build.log`: build em diretório independente vazio.
- `validation/round3/clean-tests.xml` e `.log`: 683 aprovados na build limpa.
- `validation/round3/final-packaging-tests.log`: nova execução de 683 casos antes do ZIP final.
- `validation/pytest-junit.xml`: resultados individuais da última execução.
- `validation/round3/results.json` e `environment.json`: contagens e ambiente.
- `validation/round3/benchmark.json`: medições do microbenchmark.
- `validation/round3/dicom-demo.log` e `dicom-demo-verified.json`: demonstração e conferência posterior independente.

Os logs intermediários também registram falhas encontradas/corrigidas durante o desenvolvimento. Não devem ser confundidos com as execuções finais nem somados como testes adicionais. `validation/round2/` e `validation/previous/` são históricos. Não foi criada integração contínua.

## 4. Demonstrações e reprodução

O pacote inclui dados artificiais e pesos pequenos definidos manualmente, não pesos anatômicos treinados. A regra demonstrada é apenas **intensidade > 0**.

```bash
cd TotalSegmentator-Swift
swift build -j 2
bash scripts/run_demo.sh
bash scripts/run_dicom_demo.sh
```

O segundo script lê um ZIP DICOM sintético e executa três inferências, produzindo NIfTI, RTSTRUCT e DICOM SEG em diretório temporário novo. Durante a inferência usa `PATH=/nonexistent`, sem iniciar Python nem unzip. Os resultados desta sessão foram lidos de volta: nibabel conferiu shape, affine e 30 voxels de foreground; um leitor DICOM independente conferiu os bits SEG e rasterizou os contornos RTSTRUCT, recuperando exatamente a máscara NIfTI. Essa conferência adicional não foi adicionada à contagem dos 683 casos.

Requisitos de compilação: Swift e zlib; no Linux também headers/biblioteca CBLAS (`libblas-dev` no provider Debian/Ubuntu declarado). No macOS o manifesto usa o Accelerate do sistema, mas a plataforma ainda requer validação própria.

Para os testes:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tests.txt
OMP_NUM_THREADS=1 bash scripts/test.sh
```

O arquivo de requisitos usa intervalos, não um lock exato das versões desta sessão. O ambiente exato está registrado no JSON. O nibabel de desenvolvimento usado aqui não está embutido no ZIP; uma instalação pelos requisitos pode selecionar outra versão dentro do intervalo. A demonstração nativa não precisa do ambiente Python.

Para montar tarefas reais já exportadas, consultar `docs/TASK_COMPOSITION.md`. `docs/MODEL_BUNDLE.md` descreve o contrato e `docs/MIGRATION_MATRIX.md` discrimina o estado dos módulos.

## 5. Ambiente e proveniência do nibabel

Build **debug**, Linux x86_64, Swift 6.2.1, modo de linguagem Swift 5; Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu, safetensors 0.7.0, scikit-image 0.26.0 e pytest 9.0.2. A BLAS usada foi a biblioteca netlib do sistema. Não houve build release nesta etapa, nem teste do Python 3.11/3.12 do plugin.

Nibabel: repositório oficial `nipy/nibabel`, commit `1d7baa6d0eba263156669f7f9e7b643a66b4a98c`, workflow run `33701120134`, artefato `9873586854`. SHA-256 do artefato: `5276d1c7f11d2a9cf907db6bdbf93bd187a7788633bb150609be55e5a42b35a8`. A versão, nome do wheel e hash correspondente estão em `validation/round3/environment.json`.

pydicom, nnunetv2 e dynamic-network-architectures não estavam instalados. Não foram usados resultados de workflows externos como validação do código Swift; o artefato externo serviu apenas para instalar o nibabel e executar testes localmente.

## 6. Pendências para a migração completa

1. Exportar e executar pesos treinados reais, reproduzir todas as configurações de tarefas/versões e demonstrar equivalência nos testes end-to-end originais, incluindo Dice e estatísticas. A inicialização de um predictor nnU-Net oficial com checkpoint treinado real não foi executada.
2. Completar os contratos, flags e utilitários ainda ausentes: variantes de preparação/resampling, receitas automáticas, licenciamento/downloads, radiomics, registro, previews e funcionalidades restantes. O executor continua recusando operações desconhecidas, sem fallback oculto.
3. Validar DICOM com ferramentas/bibliotecas receptoras e corpus representativo; ampliar codecs/formas de aquisição faltantes e avaliar segurança/memória para arquivos grandes.
4. Integrar o backend ao projeto nativo do plugin, substituindo o bridge apropriado e conciliando a árvore Python histórica com a distribuição instalada 2.18.0. A aprovação desta seleção não valida as 45 tarefas do plugin atualizado.
5. Compilar, assinar e instalar no macOS; executar os testes de aceitação em Horos e OsiriX; medir memória, latência e qualidade com volumes reais. Accelerate no Mac e qualquer futura GPU exigem evidência independente.

**Conclusão:** esta etapa entrega avanço funcional verificável, não um substituto integral ou clinicamente validado do TotalSegmentator. O ZIP contém a árvore atualizada, testes Python, adapters, demonstrações e evidências; não contém binários Linux, frameworks proprietários, ambiente virtual ou pesos clínicos.
