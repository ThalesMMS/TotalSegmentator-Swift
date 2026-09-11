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

## Continuação 0.2: pipeline completo do bundle

A ressalva acima sobre dados já preparados aplica-se a `predict_graph`. A nova operação `segment`
faz preparação e restauração nativas, a partir de **uma** das alternativas `data`/`affine`,
`input` (arquivo NIfTI ou diretório DICOM suportado) ou `inputs` (lista de canais em arquivos/diretórios).
É obrigatório passar `model_directory`; `task` e os flags fast/fastest precisam corresponder ao manifesto.
Opções não reconhecidas são recusadas. `return_data=false` evita enviar o volume de saída por JSON;
a CLI usa essa opção e escreve arquivos nativamente.

```json
{
  "protocol": 1,
  "id": 1,
  "operation": "segment",
  "input": "examples/synthetic/input.nii.gz",
  "model_directory": "examples/synthetic/model",
  "task": "synthetic",
  "output": "/tmp/a-new-segmentation.nii.gz",
  "ml": true,
  "device": "cpu",
  "return_data": false
}
```

O resultado inclui `provenance`, `segmentation` quando solicitado e `statistics` quando ativado.
A escrita pelo pipeline tem a política de não sobrescrever descrita em README.
`read_dicom` recebe `path` do diretório e retorna `data`, `affine`, `mapping` e `source`.
`dicom_to_nifti` recebe `path` e `output`, recusa arquivo de saída existente e retorna metadados da fonte.

Operações adicionais: `nnunet_preprocess`, `nnunet_normalize`, `nnunet_resample`, `sha256`,
`label_xml` e `parse_label_xml`. Os testes Python contêm exemplos executáveis desses contratos.
`label_xml` retorna XML como base64; `parse_label_xml` recebe XML em base64 e retorna o mapa de labels.

O protocolo atual não implementa cancelamento remoto de uma requisição em curso.
A biblioteca possui CancellationToken entre etapas/patches; a ligação a sinais, UI e ciclo de vida do plugin não foi feita.

## Operações acrescentadas na etapa 0.4

- `nnunet_build_graph`: recebe `architecture` (especificação normalizada 3D), `weights`
  (arquivo safetensors) e `patch_size`. Constrói e valida o grafo em Swift; retorna um
  `ts-swift-graph-v1`. Não interpreta Python nem carrega pickle.
- `historical_task_recipe`: recebe `reference="historical-b9e0de6"`, `task=total|total_mr`
  e `profile=standard|fast|fastest`. Retorna metadados/partes/classes, nunca predições nem pesos.
- `nnunet_resample` mantém o contrato anterior e aceita em `settings` os campos opcionais
  `backend="torch"`, `mode`, `aniso_axis_mode`, `memefficient_seg_resampling`. A omissão do
  backend preserva o comportamento spline anterior. Ver `CHECKPOINT_CONVERSION.md`.

`validate_bundle` e o preflight de inferência agora conferem **todos** os artefatos declarados
no mapa SHA-256, inclusive os registros de conversão/proveniência adicionados pelo importador.
A validação dos hashes não executa inferência nem estabelece paridade clínica ou autenticidade.
