# Relatório de entrega — TotalSegmentator em Swift

**Data:** 10 de setembro de 2026  
**Estado:** implementação parcial experimental, compilada e testada nos limites descritos abaixo.  
**Repositório de referência:** `ThalesMMS/TotalSegmentator-OsiriX-Horos-Plugin-dev`  
**Commit de referência:** `b9e0de67059799e93e63a9f09bbfd99a300312d9`

## 1. Resultado e critério de aceitação

Foi produzido um pacote SwiftPM com algoritmos nativos de volumes, um executor de redes 3D em CPU, adaptadores Python e testes escritos em Python. O código entregue em `Sources/` contém **17 arquivos Swift e 1.655 linhas**, sem contar `Package.swift` nem os dados JSON do catálogo. Os adaptadores contêm 15 arquivos Python, com 379 linhas.

**O pedido integral ainda não foi atendido:** não foi concluída a reimplementação de todo o TotalSegmentator, nem executada/aprovada toda a suíte original sobre uma versão Swift equivalente. A função pública de alto nível `totalsegmentator(...)` ainda lança `UnsupportedOperation`, deliberadamente. Não há fallback oculto para o backend Python original.

A entrega é código-fonte de desenvolvimento, não um plugin instalado ou pronto para uso assistencial. Não foi feito commit, push, pull request ou alteração do repositório remoto.

## 2. Distinção importante no próprio repositório

O documento `BACKEND_UPGRADE_2_18_0.md`, no commit fixado, informa que a pasta `totalsegmentator/` da raiz é um **backend histórico de referência**. O plugin executa a **distribuição instalada TotalSegmentator 2.18.0**, fixada pelos manifests do ambiente, e não essa pasta raiz.

Esta implementação tomou como referência interfaces, algoritmos e catálogos da pasta histórica e testes disponíveis no snapshot. Traduzir essa pasta, mesmo integralmente, não substituiria por si só o runtime usado pelo plugin. A comparação com a distribuição instalada 2.18.0 e a integração com o plugin continuam pendentes.

Os 45 mapas de classes nativos desta entrega correspondem ao catálogo histórico verificado pelos hashes originais. Não se deve equipará-los às 45 tarefas expostas pelo plugin atualizado: os dois registros têm papéis diferentes.

## 3. Código efetivamente implementado

| Componente | Conteúdo |
|---|---|
| Volumes e geometria | Tensores, shape/strides, matrizes affine 4×4, inversão, espaçamento, orientação, transposição e flips |
| Recortes | Bounding box, crop, uncrop e atualização de origem física |
| Morfologia | Componentes conexas, maior componente, intervalos de tamanho, filtragem multilabel, dilatação/erosão e extração de pele |
| Reamostragem | Splines separáveis de ordens 0–5, extensão nearest e convenções comparadas com SciPy |
| NIfTI | Leitura/escrita NIfTI-1 single-file, tipos escalares implementados, endian, scaling, affine, gzip e labels XML básicos |
| Catálogos | Oito exports de mapas/metadados, com conteúdo validado pelos hashes tipados dos testes originais |
| Brush ROIs | Projeção LPS/RAS sobre planos do viewer, máscaras RAW e manifesto |
| Estatísticas | Volume e intensidade média/mediana, conversão inicial para int16 e filtro de bordas |
| Redes 3D | Convolução, convolução transposta, normalizações, ativações, pooling, concatenação, conexões residuais e leitura safetensors |
| Inferência inferior | Janelas deslizantes, pesos gaussianos, espelhamentos e ensemble de logits sobre dados já preparados |
| Interoperabilidade | Biblioteca SwiftPM, executável JSON-lines `ts-swift`, adaptadores Python e exportador offline PyTorch FX |

Os kernels de processamento são executados em Swift. Os adaptadores mantêm conversões de tipos, transporte e compatibilidade com interfaces Python. O exportador usa PyTorch para converter uma rede antes de sua execução nativa. A gzip utiliza a zlib do sistema. O pacote não contém pesos reais do TotalSegmentator.

## 4. Validação executada

O comando final foi:

```bash
TS_CONFIGURATION=release bash scripts/test.sh
```

| Conjunto | Casos aprovados | Observação |
|---|---:|---|
| Original: `test_device_type.py` | 2 | Sintaxe dos dispositivos |
| Original: `TestMapToBinaryCompatibility` | 5 | Exports, hashes, contagens, labels e identidade de alias |
| Original: `test_resampling_backend_selection.py` | 6 | Contratos com mocks; não validam GPU real |
| Novo: `test_native_numeric.py` | 118 | Reamostragem, máscaras, geometria, NIfTI, ROIs, estatísticas e erros |
| Novo: `test_native_network.py` | 24 | Comparações com PyTorch e testes do executor |
| Novo: `test_adapters.py` | 17 | Interfaces, tipos, mutações e falha explícita da API ainda ausente |
| **Total da seleção executada** | **172** | **13 originais + 159 novos; zero falhas, erros ou skips** |

Esse total **não é a contagem de testes de toda a suíte original**. Foram incluídos três arquivos originais; os demais testes do repositório não estão todos no ZIP.

A pequena U-Net 3D sintética foi exportada e executada em Swift. O erro absoluto máximo dos logits contra PyTorch foi **`3.84346372e-07`**. Esse resultado se refere à rede/caso sintético testado, **não** à segmentação clínica com TotalSegmentator ou à validação de Dice do pipeline completo.

Os testes de reamostragem comparam resultados a SciPy; os testes nativos de NIfTI usam oráculos independentes de bytes, `struct`, `gzip` e NumPy. Não houve execução de interoperabilidade real com nibabel nesta sessão, pois nibabel não estava instalado. A leitura de qform existe, mas a validação de geometria NIfTI aqui se concentrou em sform.

### Integridade dos testes originais

Os três arquivos copiados são byte a byte iguais aos blobs do snapshot:

| Arquivo | Git blob SHA-1 |
|---|---|
| `test_device_type.py` | `70e1779ce2db3ee75225c9a858f7c65d97661c9e` |
| `test_map_to_binary.py` | `68905cb0cb904e7b29b9866e8ba1e8266679fede` |
| `test_resampling_backend_selection.py` | `7f53759d64643d2a0ce0a232ea25085b7adafa0b` |

Os hashes são verificados por `tools/verify_upstream_copies.py`. O teste original de tamanho dos arquivos não é contado sobre a árvore standalone, pois seus diretórios originais estão ausentes. Um teste novo verifica os arquivos reais deste pacote. No runner para um checkout completo, o teste original continua inalterado.

### Evidências incluídas

- `validation/final-tests.log`: log final da execução.
- `validation/pytest-junit.xml`: resultados individuais e contagens.
- `validation/build-release-final.log`: compilação otimizada concluída.
- `validation/results.json`: ambiente, contagens e limitações em formato estruturado.
- `validation/upstream-blobs.json`: identidades dos testes originais.

## 5. Ambiente e builds

Builds debug e release concluídos em **Linux x86_64, Swift 6.2.1**, usando modo de linguagem Swift 5. O build release foi executado com `-Xswiftc -no-whole-module-optimization` e dois jobs. A plataforma macOS 14 declarada no manifest não constitui comprovação de build no macOS.

Testes: Python **3.13.5**, NumPy **2.3.5**, SciPy **1.17.0**, pytest **9.0.2**, PyTorch **2.10.0+cpu** e safetensors **0.7.0**. O ambiente Python 3.11/3.12 do plugin original não foi validado por esta execução. Nibabel e pydicom não estavam instalados.

O ZIP não inclui a pasta `.build`, binários Linux, ambientes virtuais, SDKs proprietários ou pesos de modelos. É necessário compilar no ambiente de destino.

## 6. Pendências para atender ao pedido integral

1. Implementar a API pública e a CLI completas, com configuração de tarefas, planos nnU-Net, seleção de modelos, pesos e políticas de licença.
2. Portar a sequência integral de preparação e restauração das imagens de cada modelo, incluindo resampling anisotrópico separate-z, normalização e operações ainda não cobertas.
3. Converter e executar pesos reais; gerar predições novas pelo pipeline Swift e executar a suíte end-to-end original, incluindo as comparações Dice acima de 0,99 previstas nos testes de referência.
4. Implementar DICOM→NIfTI, RTSTRUCT/DICOM SEG e os demais módulos ausentes, como radiomics, registro, previews e utilitários.
5. Substituir/integrar o bridge do plugin, conciliar o backend histórico com o runtime instalado 2.18.0, compilar no macOS e validar em Horos/OsiriX.

A situação por módulo está em `docs/MIGRATION_MATRIX.md`. Os testes do executor não eliminam essas pendências.

## 7. Limitações práticas e reprodução

O executor de redes é uma referência CPU com valores Double. Não utiliza Metal, MPS, CUDA ou CoreML, nem foi medido em volumes clínicos grandes. O transporte JSON/base64 copia volumes e pode elevar o uso de memória. Redes ou operações não suportadas falham explicitamente. O parser não foi auditado como fronteira para arquivos hostis.

Para reproduzir a seleção validada:

```bash
cd TotalSegmentator-Swift
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tests.txt
TS_CONFIGURATION=release bash scripts/test.sh
.build/release/ts-swift --capabilities
```

O script `scripts/run_upstream.py` permite apontar os adaptadores para um checkout original sem alterar os testes. **A suíte completa deverá falhar enquanto as operações ausentes não forem implementadas.** O runner não transforma essas falhas em skips. Também não certifica como Swift uma predição antiga que um teste apenas leia do disco.

**Conclusão:** há código nativo executável e evidência verificável de 172 casos aprovados na seleção descrita. Não há, nesta entrega, substituto integral do TotalSegmentator ou do backend instalado do plugin.
