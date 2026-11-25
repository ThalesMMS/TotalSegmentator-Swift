# Matriz de entrega e suporte

Esta matriz acompanha o [roadmap #1](https://github.com/ThalesMMS/TotalSegmentator-Swift/issues/1).
O marco anatômico é `total/fast`, Dataset297, fold 0, 3 mm, 117 estruturas, sem TTA; a extensão #18 cobre o
`total` standard de 1,5 mm em cinco partes e a seleção de estruturas.

Desde 25/11/2026 o aparelho físico de referência é o **iPhone 13 Pro Max**, por decisão do dono do projeto. As
evidências físicas estão em [IPHONE_VALIDATION.md](IPHONE_VALIDATION.md); as do iPad Pro M4
([IPAD_BASELINE.md](IPAD_BASELINE.md)) ficam como histórico.

## Plataformas

| Componente | Mínimo declarado | Verificação local |
| --- | --- | --- |
| Core compacto (`TotalSegmentatorCore`) | `Package.swift`: macOS 14, iOS 17; não depende de MLX | 60 testes no Mac |
| Pacote MLX Swift | iOS 17 / macOS 14, GPU Apple; MLX Swift 0.32.3 | Testes do orquestrador, store, download e opções no Mac; forward e volume no iPhone |
| IsiX (integração) | iOS/iPadOS 26 / macOS 26 | Release (-O) com hooks de teste instalado no iPhone por Xcode 27.2 |
| iPhone 13 Pro Max (A15, 5,51 GiB, iOS 27.2.1) | aparelho de referência | Operadores, 20 forwards por precisão, protocolo de volume, paridade, overlay, ciclo de vida, offline |
| Simulador | interface e fixtures | Recusa a inferência MLX; não é evidência de GPU |
| Outros iPhones/iPads | não medidos | A admissão compara a estimativa com o limite real do processo e recusa antes da carga |
| Linux | core sem GPU | Não executado nesta entrega |

Não há fallback remoto: sem GPU Apple ou sem memória, o app recusa com a mensagem do motivo.

## Evidências por etapa

| Issue | Evidência no iPhone 13 Pro Max e no Mac | Limites registrados |
| --- | --- | --- |
| #2 | Host Release (BenchmarkApp e IsiX) instalado; amostragem de 50 ms (maior intervalo 54,2 ms); app vazio, exame aberto, modelo, run e descarte separados; envelope e admissão dinâmica | Teto total de 3 GiB substituído pelo limite real do processo com reserva (IsiX #2761); um run frio chegou a 3,39 GiB por causa do viewer |
| #3 | Conversão refeita em ambiente limpo: pesos FP32/FP16 com os mesmos SHA-256; patch nominal PyTorch real | Ambiente em Python 3.12 com as versões fixadas (o lock cita 3.14.7) |
| #4 | Oito operadores 3D FP32 e FP16 no A15, dois processos; custo da primeira execução 2,29 s / 0,93 s | Outros aparelhos não medidos |
| #5 | Inventário de VM no pico: nenhuma região do tamanho do volume em Float64/Float32; labelmap UInt8 | O trace do Instruments foi gravado, mas suas tabelas de alocação não são exportáveis por linha de comando |
| #6 | Paridade do volume inteiro no iPhone (MELANIX 99,99676%, Cenovix 99,97628%) a partir do DICOM do viewer | — |
| #7 | 20 forwards FP32 no iPhone: zero logits fora da tolerância, ativo MLX estável, zero após descarregar | Diagnóstico 32³ continua negativo (histórico) |
| #8 | 40 blocos no MELANIX; maior região Metal 703 MiB; tempos e picos do protocolo | — |
| #9 | Rótulos na grade original idênticos em forma e geometria; overlay sem costuras nas capturas | — |
| #10 | FP16: paridade nos volumes e no 1,5 mm; FP32 aprovado no patch; FP16 fora da tolerância FP32 no patch (negativo esperado) | — |
| #11 | Admissão recusou runs sem jetsam sob memória real baixa; cache MLX limitado durante o run (regressão da IsiX #3109 corrigida); residual −11,6 MiB | O footprint do viewer cresce com os resultados salvos da série |
| #12 | Cancelar: próximo quadro em 24 ms, worker em 157 ms; troca de série e background real cancelam e preservam o resultado; XCUITest com toques reais (painel, lista de séries, botão Home) aprovado; estado `serious` real sem cancelamento | `critical` não foi atingido |
| #13 | Capturas reais com overlay alinhado em cortes, zoom, pan, rotação e flips; p95 de quadro durante a inferência | Rolagem contínua deixa o run 5–6× mais lento (GPU compartilhada) |
| #14 | Modelo incluído no app; partes 291–295 instaladas e validadas pelo store; em modo avião e sem Wi‑Fi o modelo incluído segmentou o MELANIX (229 s, 114 estruturas salvas) e os rádios voltaram ao estado original | A importação de uma pasta pelo seletor do Files ainda não concluiu no aparelho |
| #15 | MELANIX (1203 cortes) e Cenovix no iPhone; example_ct, aorta, pulmonary e MELANIX no Mac; gates FP32/FP16 separados | Concordância de implementação, não validação clínica |
| #16 | 3 frios (110–127 s) e 10 aquecidos (140–153 s), incremento ≤ 1.851 MiB, residual dentro do limite | Uma recusa na 1ª chamada aquecida e um pico de 3,39 GiB, registrados |
| #17 | Guia, matriz, scripts e registros públicos; código sincronizado com o IsiX | Corpus de três séries públicas além do example_ct |
| #18 | `roiSubset` idêntico ao upstream (FP32); 1,5 mm no iPhone: Cenovix concluído em 76 s; MELANIX recusado pela admissão | 1,5 mm de corpo inteiro não cabe neste aparelho com o viewer aberto |

Os relatórios agregados ficam em `validation/mlx/iphone`. Pesos, máscaras, capturas de tela, logs e
identificadores do aparelho permanecem no diretório privado `.mlx-validation`, ignorado pelo Git.

## Reconstrução

1. Instale o ambiente fixado em `requirements-mlx-export.txt` e prepare os bundles conforme
   [MLX_MODEL_CONVERSION.md](MLX_MODEL_CONVERSION.md).
2. O código de integração vive no IsiX (`Isis-DICOM-Viewer`), que vendoriza este pacote em `TotalSegmentator-Swift/`.
   Este repositório é sincronizado com essa cópia.
3. Compile o IsiX em Release para o aparelho e repita as medições com os scripts de
   [IPHONE_VALIDATION.md](IPHONE_VALIDATION.md#reproduzir).

Não se distribuem dados clínicos ou pesos convertidos neste repositório. O modelo `total fast` FP16 incluído no
IsiX traz licença e proveniência da fonte oficial.
