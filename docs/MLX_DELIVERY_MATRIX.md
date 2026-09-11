# Matriz de entrega e suporte

Esta matriz acompanha o [roadmap #1](https://github.com/ThalesMMS/TotalSegmentator-Swift/issues/1).
O marco anatômico é `total/fast`, Dataset297, fold 0, 3 mm, 117 estruturas, sem TTA.
O modelo de 1,5 mm em cinco partes é a extensão posterior #18.

## Plataformas

| Componente | Mínimo declarado | Verificação local |
| --- | --- | --- |
| Core CPU independente | Ver `Package.swift`; não depende de MLX | 865 regressões CPU e 16 testes compactos passaram no Mac |
| Pacote MLX Swift | iOS 17 / macOS 14, GPU Apple Silicon; pin exige compilador Swift 6.3 | Forward anatômico no Mac e iPad M4; nove testes de manifesto/store passaram no Mac |
| Fork Isis | iOS/iPadOS 26 / macOS 26 | Build completo Release iOS assinado passou com Xcode 26.6 / Swift 6.3.3 |
| iPad físico | iPad Pro 13 M4, iPad16,5, iPadOS 27.0 build 24A5430a | Operadores, 20 forwards nominais por precisão e trace Metal passaram; conferir protocolo de volume em `IPAD_BASELINE.md` |
| Simulador iOS | Interface e fixtures técnicos | Inferência MLX recusada explicitamente; não fornece evidência de GPU física |
| Outros iPhones/iPads | Não medidos | Compatibilidade de API e memória precisam de validação própria |
| Linux | Core CPU sem dependência GPU | Não foi executado um gate Linux nesta implementação |

Os mínimos declarados não significam que todos os aparelhos nessas versões têm memória
suficiente. O app verifica disponibilidade dinâmica e pode recusar o perfil antes da carga.
Não há entitlement de memória ampliada nem fallback remoto.

## Evidências por etapa

| Issue | Implementação/evidência disponível | Aceite ainda necessário |
| --- | --- | --- |
| #2 | Host assinado, sampler 50 ms, footprint, memória disponível, MLX, signposts e envelope fixado; fases medidas separadamente | Legado antigo sofreu jetsam a 4,847 GiB; proteção final recusou antes da alocação. Falha histórica preservada |
| #3 | Conversor oficial fixado; duas conversões idênticas; 82 tensors verificados; referências PyTorch reais; licenças e hashes registrados | Artefatos permanecem locais; pesos fora do Git |
| #4 | Pacote isolado; operadores físicos FP32/FP16; CPU preservado; trace Metal; suporte declarado e observado separados | Outros aparelhos e Linux não foram medidos |
| #5 | Views sem cópia; Float32; labelmap UInt8/UInt16; geometria e IDs extremos testados; inventário estático e footprint físico | Trace Allocations não foi coletado: attach não localizou o PID e lançamento pelo Instruments não iniciou o app |
| #6 | Pré-processamento público idêntico à referência; export físico do Isis com 3.479.670 Float32 bit-idênticos, incluindo rescale por frame | Inventário estático disponível; trace de alocações integrado pendente |
| #7 | Rede real, nominal FP32 dentro da tolerância contra PyTorch e MLX Python, 20 forwards físicos estáveis | Diagnóstico 32³ tem 11 outliers e permanece negativo; contagem de transferências por trace ainda não consolidada |
| #8 | Patches fixos; saída por quatro canais; escores em arquivo por bandas; overlap CT-461-A FP32 idêntico; protocolo físico final aprovado | Inventário estático disponível; atribuição de alocações integrada pendente |
| #9 | Política oficial de acumulação; argmax por bandas; restauração compacta; testes de geometria | Inspeção de overlay e inventário físico; só o plano interno identidade 3 mm é admitido |
| #10 | FP16 aprovado no corpus e iPad: mediana aquecida 15,160 s, maior pico final 2,2725 GiB; FP32 excedeu meta incremental e v2 o recusa | Ganhos medidos no M4; não extrapolar para outros aparelhos ou generalização clínica |
| #11 | Admissão v2, teto/reserva; recusas físicas controladas; cache/active MLX zeram; residual após dez repetições −19,734 MiB | Cancelamento por notificação UIKit passou; pressão real do sistema ainda não foi exercitada |
| #12 | Task/token, identidade da execução, cancelamento, política térmica e invalidação de autorun tardio; background real por CoreDevice preservou máscara e liberou worker em 968,86 ms | Apresentação visual do cancelamento, troca real de série, Files e hitches pendentes; os estados térmicos foram injetados, não aquecimento real |
| #13 | Labelmap único; máscaras do corte visível; integração no host MTK; phantoms de duas estruturas/UInt16, eixos, bordas, rotação/flips/zoom/pan passaram | Duas tentativas XCTest falharam antes dos testes; QuickTime sem imagem utilizável; inspeção da composição física permanece pendente |
| #14 | Instalação por staging/hash, seleção persistente, remoção; seis testes de store; carga fria observada em 0,190–0,214 s, com até 567,28 MiB totais nessa fase | Picker Files e execução em modo avião não foram exercitados; nenhuma configuração de rede foi alterada |
| #15 | Três arquivos públicos e CT-461-A passaram nos gates fixos; phantoms geométricos; quatro exports do build físico final idênticos ao Mac FP16 | Dez máscaras aquecidas não foram exportadas individualmente; cobertura do corpus e gate visual permanecem explícitos |
| #16 | Três processos frios e dez chamadas aquecidas finais passaram tempo, pico, incremento, residual e sampler; todos os failures anteriores preservados | Hitches e demais interações/lifecycle têm gates separados |
| #17 | Guia, matriz e patch de 64 arquivos reproduzido/verificado; build Release, testes e smoke do binário posterior de lifecycle passaram | Marco aberto pelos gates de tela ativa, interação/offline e atribuição de alocações; fontes ainda locais, sem push |
| #18 | Escopo posterior definido | Cinco modelos de 1,5 mm, execução sequencial e prova física próprios |

As linhas descrevem evidências e pendências; não autorizam fechar issues pela presença de código.
Os relatórios agregados ficam em `validation/mlx`. Pesos, entradas, máscaras privadas,
geometria clínica, traces brutos e identificadores do aparelho permanecem ignorados pelo Git.

O protocolo de três processos frios e dez chamadas aquecidas pertence ao executável
`d57e27b9…5bc0`; não registrou o estado de ativação da janela. O smoke posterior
`fbc81a17…08b4` encontrou uma janela/key window em `foregroundInactive` e passou a
inferência em 15,487 s, com máscara idêntica. Os tempos chegam à publicação do
labelmap no estado do viewer; apresentação de frames e responsividade com tela
ativa ainda precisam de medição. A falha do probe não demonstra defeito no overlay.

## Reconstrução

1. Instale o ambiente offline fixado em `requirements-mlx-export.txt` e prepare os bundles
   conforme [MLX_MODEL_CONVERSION.md](MLX_MODEL_CONVERSION.md).
2. Reproduza a cópia do Isis com [integration/README.md](../integration/README.md).
   O patch e seu manifesto registram a base e os hashes das fontes resultantes.
3. Compile o target Isis em Release com assinatura de desenvolvimento e selecione o iPad.
   O script `scripts/ios_device_isis.py` mantém seleção e assinatura em configuração local ignorada.
4. Importe o modelo pelo Files no menu TotalSegmentator e abra uma série CT estática com
   geometria regular. O botão executa a segmentação local e o menu permite remover a sobreposição.
5. Para repetir medições, siga [IPAD_BASELINE.md](IPAD_BASELINE.md). Captura de tela e profiler
   são execuções separadas dos runs usados para as metas de tempo e memória.

Não se distribuem dados clínicos ou pesos no patch. A instalação dos modelos inclui a licença
e proveniência da fonte oficial. Estes testes avaliam concordância de implementação, não
acurácia clínica contra segmentações humanas.
