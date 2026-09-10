# Protocolo local v1

Uma requisição JSON por linha em stdin; uma resposta JSON por linha em stdout. Sem servidor HTTP. O transporte é destinado a testes e integração inicial, não a grandes volumes em produção.

```json
{"protocol":1,"id":1,"operation":"capabilities"}
```

Toda resposta inclui `protocol: 1`, `backend: "swift-native"`, `id` e `ok`. Em caso de sucesso, há `result`. Em caso de falha, há `error.code` e `error.message`; não há fallback Python.

Um tensor é representado por `shape`, `dtype: "<f8"` e `base64` de doubles little-endian em ordem C. Para chamadas manuais pequenas, `values` pode substituir `base64`/`dtype`.

```json
{"operation":"bbox","data":{"shape":[2,2,2],"values":[0,0,0,0,0,0,0,1]},"outside":0,"addon":[0,0,0]}
```

Volumes usam `data` mais `affine`: array achatado de 16 números ou quatro linhas de quatro números. A última linha deve ser `[0,0,0,1]`. As coordenadas físicas são RAS. Planos do viewer fornecem posições/direções em LPS, convertidas explicitamente antes da amostragem.

Convenções: limites de bbox são semiabertos `[start,end)`; arrays de imagens têm eixos `(x,y,z[,t])`; redes recebem `(N,C,D,H,W)` já pré-processado. Não existe conversão implícita de um exame para o layout/normalização esperado por um modelo.

As operações disponíveis e o marcador explícito `complete_totalsegmentator_replacement: false` são publicados por `--capabilities`. O protocolo não deve ser confundido com a CLI original TotalSegmentator. Um formato/operação não suportado precisa ser tratado como falha, não como saída vazia válida.

Operações que escrevem arquivos aceitam caminhos locais. `write_nifti` e `roi_manifest` podem substituir arquivos no destino fornecido; use diretórios exclusivos por execução. O executável não deve receber solicitações de terceiros não confiáveis sem uma camada adicional de validação e isolamento.
