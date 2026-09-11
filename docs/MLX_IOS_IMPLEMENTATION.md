# TotalSegmentator nativo no iPad

Implementação experimental do roadmap [#1](https://github.com/ThalesMMS/TotalSegmentator-Swift/issues/1).
O modelo implementado é **`total`, perfil `fast`, Dataset297, fold 0, 3 mm, sem TTA**:
117 estruturas e fundo. O modelo padrão de 1,5 mm em cinco partes ainda não está implementado no backend MLX.

## Código e execução

- `Sources/TotalSegmentatorCore/Compact*.swift`: intensidades Float32, geometria Double, rótulos UInt8/UInt16 e pré/pós-processamento.
- `MLX/Sources/TotalSegmentatorMLX`: rede PlainConvUNet, pesos, operadores GPU, cache e cancelamento.
- `MLX/Sources/TotalSegmentatorMLXPipeline`: execução por volume e instalação local dos modelos.
- `BenchmarkApp`: aplicativo Release de medição no iPad físico.
- A integração do viewer fica na cópia local irmã `Isis-DICOM-Viewer-TotalSegmentator-Swift`,
  em `Packages/Sources/ViewerUI/NativeSegmentation`. O projeto original `Isis-DICOM-Viewer` é preservado.
  O [patch reproduzível](../integration/README.md) inclui a integração e verifica cada arquivo por hash.
  A [matriz de entrega](MLX_DELIVERY_MATRIX.md) distingue suporte declarado e gates medidos.

O runtime não interpreta Python, não executa subprocessos nem acessa um serviço de inferência.
O aplicativo e a pipeline usam Swift; MLX usa suas bibliotecas nativas C++ e Metal.
Python é usado somente no Mac para converter pesos e produzir/comparar referências.

Prepare os bundles conforme [MLX_MODEL_CONVERSION.md](MLX_MODEL_CONVERSION.md).
O aplicativo permite importar a pasta pelo Files. A instalação copia os arquivos em blocos,
verifica pesos, planos, rótulos, proveniência e licença e só então publica o diretório verificado.
Uma importação inválida preserva as instalações anteriores. Os modelos podem ser selecionados
e removidos pelo menu do botão TotalSegmentator; o último modelo selecionado é restaurado.

O MLX exige GPU Apple Silicon física. O simulador pode testar a interface e fixtures técnicas,
mas recusa a inferência MLX. O core CPU continua independente do pacote MLX.

## Pipeline e memória

1. O Isis entrega uma view somente de leitura sobre seus pixels originais decodificados pelo GDCM,
   com slope/intercept por frame. Não é criada uma cópia integral Double do exame.
2. A view reorganiza eixos e sinais sem copiar o volume. A reamostragem externa de 3 mm segue
   a ordem das operações do SciPy em Double, inclusive o cast Int32 quando há mudança de spacing.
   Somente o resultado compacto e a normalização são armazenados em Float32.
3. A rede recebe um patch `[112,112,128]` DHW por vez. Intensidades não são reduzidas a Float16;
   o bundle selecionado define a precisão das convoluções. Estatísticas de InstanceNorm continuam Float32.
4. A saída permanece na GPU e atravessa a fronteira em grupos de quatro canais. O acumulador
   usa um arquivo temporário privado e bandas limitadas, sem vetor CPU integral de 118 canais.
5. A política padrão reproduz os arredondamentos Float16 do acumulador oficial: atualização dos
   escores, soma dos pesos e divisão final. Os arquivos de escores usam dois bytes por elemento.
   A política Float32 continua disponível explicitamente para experimentos.
6. O argmax usa apenas o melhor escore e o rótulo corrente. Para o Dataset297, a grade interna
   já é 3 mm e a restauração interna dos logits é identidade. A máscara externa é restaurada
   por vizinho mais próximo na geometria original. Planos não suportados são recusados.
7. O viewer guarda um labelmap inteiro compacto e materializa máscaras apenas para o corte
   visível e os segmentos habilitados. Não guarda uma máscara binária por órgão e por volume.

Para um exame de 512 × 512 × 461, um labelmap UInt8 tem payload de 115,25 MiB.
Esse número não é o footprint do aplicativo. A telemetria mede o processo completo; alocações
Metal já estão incluídas nele e não devem ser somadas novamente.

O [inventário de buffers](../validation/mlx/volumes/buffer-inventory.json) registra tamanhos
calculados a partir do código e das dimensões validadas do CT-461-A. A entrada normalizada
ocupa cerca de 13,27 MiB, o chunk de quatro canais 24,5 MiB, e os escores em disco cerca de
815 MiB. O scratch de uma banda Float32 é limitado a 16 MiB, com até 8 MiB adicionais
durante conversão Float16. Esses números descrevem buffers com durações distintas;
não substituem um trace de alocações ou a medição do pico do processo.

Uma sessão por processo protege a carga do modelo durante toda a execução do volume.
Cancelamento, mudança de série, saída da tela e passagem ao background descartam o resultado
pendente. Pressão de memória interrompe a execução nos limites dos blocos/chunks; um comando
Metal já submetido termina antes da liberação. Arquivos de escores são removidos no sucesso e no erro.
No iPad, estados térmicos `serious` e `critical` impedem novas execuções e cancelam
a execução corrente. Uma instalação de modelo pode terminar depois de sair da tela,
mas sua intenção de executar automaticamente é invalidada ao sair, trocar de série
ou perder a cena ativa. O modelo instalado continua disponível para a próxima execução.
A admissão inicial usa disponibilidade dinâmica, reserva de 256 MiB e teto de processo de 3 GiB.
A política `ipad-ct461-v2` estima mais 2.200 MiB para FP16 e 2.850 MiB para FP32,
com margem sobre os maiores incrementos medidos no Isis. Esse orçamento é uma
admissão conservadora para o perfil medido, não uma garantia para qualquer exame.

## Evidência obtida

Os relatórios de [volumes](../validation/mlx/volumes/summary.csv) registram versões, pesos,
precisão, geometria, Dice, presença, volumes por estrutura e distâncias de superfície.
Os três arquivos públicos não estabelecem três pacientes independentes nem validação clínica.

| Comparação com a referência oficial | example_ct | aorta | pulmonary |
| --- | ---: | ---: | ---: |
| Voxels diferentes, rede Float32 | 0 | 8 | 0 |
| Concordância, rede Float16 mista | 99,9793% | 99,9797% | 99,9604% |

Ambos os modos passaram seus limites publicados, com a geometria original preservada e sem
desaparecimento de estruturas. O pré-processamento dos três casos e o mapa gaussiano nominal
foram idênticos, elemento por elemento, aos arquivos de referência.

No CT-461-A, com oito patches sobrepostos, o volume completo no Mac também passou:
FP32 produziu zero diferenças em 120.848.384 voxels; FP16 teve concordância de
99,9849% e Dice mínimo elegível de 0,99510. A geometria foi preservada e nenhuma
estrutura desapareceu. Os tempos de pipeline foram 43,22 s e 36,19 s, respectivamente.
Esses tempos excluem a leitura NIfTI do validador e não representam desempenho no iPad.

A política inicial de acumulação Float32 falhou no limite de Dice de uma estrutura pequena
do caso pulmonary. A reprodução dos arredondamentos oficiais corrigiu essa diferença;
os relatórios negativos permanecem em `.mlx-validation/volumes` e o limiar não foi alterado.

No iPad Pro M4 físico, o patch nominal Float32 passou todos os 189.464.576 logits da tolerância
`1e-4 + 1e-3 × abs(referência)`, com rótulos idênticos. A precisão mista alterou 451 dos
1.605.632 rótulos nesse patch e não satisfaz a tolerância de logits Float32, como registrado.
Em 20 forwards por precisão, os picos de processo foram 2,493 GiB em FP32 e
1,808 GiB em FP16, sem crescimento contínuo entre as execuções. Após descarregar,
memória ativa e cache MLX voltaram a zero. Um trace separado registrou 304 intervalos
GPU e zero erros de command buffer. São medições do host de inferência, não do Isis
com o exame aberto.

A convolução transposta original do MLX apresentou resultados não determinísticos no patch
nominal. A implementação atual usa multiplicação de matrizes com oito fases e reorganização
dos eixos, válida para kernel 2/stride 2 sem sobreposição. O caso nominal permanece como regressão.

Validação local: 865 regressões CPU, 16 testes da pipeline compacta e nove testes de
manifesto/instalação passaram. O build completo Release iOS do Isis passou e os
quatorze testes Mac focados em segmentação/overlay/admissão/políticas de lifecycle e 21 de licenças/proveniência
passaram sem falhas ou skips. O lint completo do fork passou. [MLX/VALIDATION.md](../MLX/VALIDATION.md) documenta também
chunks, cancelamento, liberação de cache e os 11 logits fora da tolerância no diagnóstico 32³.

## Volumes completos no iPad

O Isis Release processou CT-461-A com o bundle FP16 instalado pelo store local.
A entrada normalizada exportada contém 3.479.670 Float32 idênticos à referência,
inclusive a aplicação dos intercepts diferentes por frame. A máscara de
120.848.384 bytes foi idêntica à saída Mac FP16. Contra PyTorch FP32, a concordância
foi 99,9849%, o Dice mínimo elegível 0,99510 e nenhuma estrutura desapareceu.
Shape e affine foram verificados na grade original. O FP32 físico também passou
com zero diferenças contra PyTorch e contra o Mac FP32.

| Medição da primeira rodada física | Resultado | Meta |
| --- | ---: | ---: |
| Pipeline até o resultado no viewer | 17,562 s | ≤180 s |
| Pico de processo | 2,2105 GiB | ≤3 GiB |
| Incremento sobre a amostra anterior à chamada | cerca de 1,843 GiB | ≤2 GiB |
| Maior intervalo observado do sampler | 50,97 ms | ≤100 ms |

O processo inteiro durou 30,949 s, incluindo importação, esperas do protocolo e
descarte. A bateria estava carregando, com thermal state nominal. O pico da fase
exame aberto foi cerca de 514,4 MiB, mas a última amostra antes da chamada já
havia retornado a cerca de 376,5 MiB. O incremento usa essa baseline imediata,
mais conservadora do que subtrair o pico transitório de abertura. Essas medidas pertencem à primeira rodada. Três processos separados e um processo
com primeira chamada mais dez repetições concluíram sem falhas de inferência.
A mediana das dez chamadas aquecidas foi 15,326 s. A auditoria do CSV encontrou
dois gaps de 817 e 462 ms, acima do gate de 100 ms, por isso essa rodada não
aprova a amostragem de memória. O coletor foi corrigido para separar
a captura da escrita em disco e contar falhas de escrita. O protocolo final abaixo
foi executado novamente com o binário corrigido.

Usando a mediana do segundo anterior a cada chamada, o maior incremento FP16
observado foi 1.940,3 MiB, cerca de 1,895 GiB. FP32 atingiu pico total de 2,8798 GiB
e incremento de 2.573 MiB: passa o teto total, mas falha a meta incremental de
2 GiB. A versão 2 da admissão usa estimativas conservadoras de 2.200 MiB para
FP16 e 2.850 MiB para FP32, mantendo teto total de 3 GiB e reserva dinâmica de
256 MiB. O perfil FP32 pode ser recusado nesse exame pela margem prevista.
Na execução física final, FP32 foi recusado antes da inferência por esse orçamento,
com pico de 555,38 MiB. A recusa é o resultado esperado da proteção, não uma
segmentação concluída. Os testes de interação e de lifecycle têm aceite separado.

O [protocolo final](../validation/mlx/ipad-final-protocol.json) usa o mesmo executável
Release em quatro processos, sem profiler nem captura de tela durante a medição:

| Medição final FP16 | Resultado | Meta |
| --- | ---: | ---: |
| Três chamadas frias | 15,604 / 15,419 / 15,322 s | ≤180 s por chamada |
| Dez chamadas aquecidas, mediana / máximo | 15,160 / 15,331 s | ≤180 s por chamada |
| Maior pico entre os quatro processos | 2,2725 GiB | ≤3 GiB |
| Maior incremento sobre a amostra anterior à chamada | 1.885,45 MiB | ≤2.048 MiB |
| Maior intervalo do sampler | 54,25 ms | ≤100 ms |
| Falhas de leitura / escrita das amostras | 0 / 0 | 0 |

Os tempos terminam na publicação do labelmap no estado do viewer; o instante de
apresentação do primeiro frame com overlay não foi medido. As medidas acima
pertencem ao executável `d57e27b9…5bc0`. O ajuste posterior de política térmica e
autorun após importação tem build e smoke separados; não transfere automaticamente
esse protocolo completo ao novo binário.

O processo aquecido inclui uma chamada inicial e dez repetições. Depois de todas
as chamadas, os bytes ativos e de cache MLX voltaram a zero; o estado térmico
permaneceu nominal. O footprint após descarte, medido pela mediana do último
segundo dessa fase, caiu de 602,627 MiB após a chamada inicial para 582,893 MiB
após a décima repetição. A variação de −19,734 MiB atende o limite residual de
64 MiB nesse protocolo. A baseline já inclui o volume que o Isis mantém em cache.

Os quatro processos finais exportaram a primeira máscara completa, idêntica à
saída Mac FP16 e aprovada contra PyTorch. As dez máscaras das chamadas aquecidas
não foram exportadas individualmente para comparação numérica. A proveniência e
essa distinção estão no [relatório de fidelidade do build final](../validation/mlx/volumes/ct461-ipad-final-build-fidelity-summary.json).

Em protocolos separados, cancelar durante a inferência preservou a máscara
anterior, removeu temporários e zerou memória/cache MLX. O worker terminou em
54,09 ms após cancelamento direto e 68,31 ms após notificação UIKit de memória.
A mudança publicada para “Cancelando…” ocorreu em menos de 0,04 ms, mas isso
não mede o instante de apresentação na tela. A notificação injetada testa o
observador do app; não demonstra comportamento sob pressão real do sistema.

O [smoke do build posterior](../validation/mlx/ipad-post-lifecycle-smoke.json),
`fbc81a17…08b4`, terminou em 15,487 s, com
[máscara idêntica ao protocolo anterior](../validation/mlx/volumes/ct461-ipad-post-lifecycle-smoke-fidelity-summary.json).
Esse run registrou uma janela com key window em `foregroundInactive`. O protocolo
anterior não registrou esse estado, portanto não se atribui a ele uma janela ativa
ou inativa por inferência. A inspeção da composição real da tela continua pendente.

No mesmo build posterior, os estados térmicos `serious` e `critical`,
[injetados pelo lab](../validation/mlx/ipad-thermal-policy.json), recusaram novas
chamadas e cancelaram o worker em 55,65 e 53,84 ms. O hardware permaneceu nominal.
O [background real por CoreDevice](../validation/mlx/ipad-background.json) também
cancelou a segunda inferência: o worker terminou em 968,86 ms, preservando a
máscara e zerando temporários, memória ativa e cache MLX. O mesmo processo Isis
foi reativado, sem alteração das configurações de rede.

A baseline técnica antiga foi encerrada por jetsam `per-process-limit`. O CSV
registrou pico de 4,847 GiB antes do encerramento. Esse resultado negativo não
é uma medida da pipeline MLX e não foi repetido desnecessariamente. Os traces e
relatórios brutos do sistema permanecem privados.
O caminho técnico agora aplica admissão antes da alocação Double. No mesmo iPad,
recusou o exame grande com mensagem de orçamento e pico de 511,14 MiB, sem jetsam.

## Reproduzir a validação por volume

```sh
cd MLX
xcodebuild -scheme ts-mlx-volume-validate -configuration Release \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath ../.mlx-validation/mac/DerivedData -jobs 2 build
cd ..
.mlx-validation/mac/DerivedData/Build/Products/Release/ts-mlx-volume-validate \
  .mlx-models/total-fast-fp32 .mlx-models/source/example_ct.nii.gz \
  .mlx-validation/volumes/final-fp32/example_ct
```

Execute os outros dois casos antes do comparador. Consulte o script de comparação para a opção
de métricas de superfície. Os dados privados, pesos, builds e relatórios brutos permanecem
ignorados pelo Git. Não há workflow de CI hospedado nem distribuição pela App Store.

Restam os gates de tela ativa, alinhamento visual/gestos, Files, troca real de
série, hitches, modo avião e pressão real de memória. A
[matriz de entrega](MLX_DELIVERY_MATRIX.md) registra essas pendências por issue.
O [probe físico](../validation/mlx/device-ui-probe-attempts.json) falhou duas vezes
antes dos testes, com `Timed out while enabling automation mode`. A captura USB
alternativa não forneceu imagem utilizável. Nenhuma configuração de rede foi alterada.
As [duas tentativas de Allocations](../validation/mlx/ipad-allocations-attempts.json)
não coletaram stacks: o attach não localizou o PID e a rota de lançamento pelo
Instruments não iniciou o app. O inventário estático não é apresentado como
atribuição de alocações observada no runtime.
As issues permanecem abertas enquanto seus critérios específicos não tiverem evidência.
