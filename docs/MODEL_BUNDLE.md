# Contrato de bundle nativo v1

Um diretório de modelo é uma unidade explícita de configuração. Ele não é um checkpoint `.pth` renomeado.
O entrypoint é `task.json`; cada fold contém `graph.json` e `weights.safetensors`.
O bundle sintético incluído é um exemplo executável e não um modelo anatômico.

## Manifesto

Campos obrigatórios:

- `format`: `ts-swift-task-v1`.
- `task`: identificador que precisa coincidir exatamente com a requisição.
- `profile`: `standard`, `fast` ou `fastest`, igualmente verificado na requisição.
- `labels`: objeto `{ "id_positivo": "nome_seguro" }`, com IDs entre 1 e 65535.
- `canonical`: se a imagem deve ser reorientada para eixos canônicos antes da preparação.
- `requires_license`: se verdadeiro, a execução é recusada enquanto a autorização não for implementada.
- `models`: lista ordenada de partes. Cada parte possui `name`, `folds`, `channel_labels` e `preprocessing`.

O nome de label deve ser seguro como nome de arquivo, sem caminhos, e não pode colidir com outro nome,
inclusive ignorando diferenças entre maiúsculas/minúsculas. Todos os labels devem ser produzidos por alguma parte.
Os caminhos de folds são relativos; `..`, caminhos absolutos e symlinks externos são recusados.

`channel_labels` associa índices de canais da rede a labels globais: `[0, 5, 31]` significa
background no canal 0, classe 5 no canal 1 e classe 31 no canal 2. Os IDs não são compactados quando há ROI subset.
Folds da mesma parte têm seus logits combinados; partes diferentes são restauradas e combinadas em sequência,
com o foreground da parte posterior substituindo foreground conflitante da anterior.
Não há decisão automática de prioridade anatômica além dessa ordem explícita.

Campos opcionais:

- `outer_spacing`: três espaçamentos **XYZ na imagem canônica**, para o estágio externo estilo TotalSegmentator.
- `outer_int32`: quantiza o resultado desse resampling para int32. Sem `outer_spacing`, não ativa um estágio separado.
- `largest_components`: labels globais cujo foreground será filtrado para a maior componente.
- `artifact_sha256`: hash hexadecimal dos caminhos `fold/graph.json` e `fold/weights.safetensors`.

O exportador preenche os hashes. O preflight valida os grafos e pesos declarados dos modelos e dependências antes da inferência, inclusive quando o ROI subset não executará todas as partes.
O hash do manifesto fica na proveniência, mas não implica assinatura, licença ou autenticidade do fornecedor.

## Plano de preparação por modelo

`spacing` e `patch_size` são dados na ordem de eixos **depois** de `transpose_forward`.
A entrada NIfTI do usuário é XYZ. O reader converte para ZYX e então aplica essa permutação.
Não forneça spacing XYZ diretamente a um plano que trabalha com outra ordem de eixos.

`normalizations` contém uma entrada por canal, com `scheme` e `use_mask`.
CTNormalization requer `mean`, `std`, `lower` e `upper`, provenientes dos dados de treinamento.
A normalização ocorre depois do recorte não nulo e antes da reamostragem.
Não se substituem percentis de treinamento por estatísticas da própria imagem silenciosamente.

`data_resampling` e `logits_resampling` contêm:

```json
{
  "order": 3,
  "order_z": 0,
  "separate_z": "auto",
  "anisotropy_threshold": 3.0
}
```

Ordens aceitas: 0–5. `separate_z` é `auto`, `always` ou `never`.
`mirror_axes` especifica os eixos de espelhamento permitidos **no tensor preparado**; só são usados com TTA ativado.
`step_fraction` controla o passo da janela entre 0 exclusivo e 1 inclusivo; `gaussian` liga a combinação ponderada.
O blending é uma referência Double; equivalência bit a bit com Gaussian/float16 do nnU-Net não foi demonstrada.

## Exportação offline

`tools/nnunet_plan.py` valida o contrato dos planos. São aceitos DefaultPreprocessor, os readers NIfTI listados no código,
normalizadores implementados e `resample_data_or_seg_to_shape`. Funções alternativas torch/CUDA de resampling
são recusadas em vez de presumidas equivalentes. Labels regionais, ignore label e cascades não são traduzidos.
A resolução de configurações herdadas existe e detecta ciclos.

`tools/export_nnunet_bundle.py` recebe um trained-model directory confiável e usa a API do nnU-Net
para inicializar o predictor. A exportação de todos os folds é feita em staging; falhas não publicam o bundle final.
`--label-map arquivo.json` associa nomes locais da rede a IDs anatômicos globais. Os planos e dataset originais
são copiados como proveniência da conversão. `conversion.json` declara que a inferência com pesos reais não foi validada.

Nenhuma tabela automática de tarefas TotalSegmentator foi inferida a partir do nome do diretório.
Modelos de tarefas com cropped input ou cascade não podem ser usados como full-series substitutos só por terem sido exportados.
A etapa 0.3 acrescenta composição explícita por `tools/compose_task_bundle.py`, registro de tarefas e execução de dependências. A tradução automática de todas as receitas de tarefas TotalSegmentator continua ausente; consulte `TASK_COMPOSITION.md`.
O runtime aceita múltiplas partes explicitadas no manifesto; sua configuração continua sendo responsabilidade da conversão validada.

## Critério para um modelo real

Converter um arquivo e compilar o grafo não comprovam paridade. Para cada task/profile, é necessário verificar
os canais, os IDs de saída, orientações, recortes, espaçamentos, normalizadores, parâmetros de janelas e folds,
e gerar novas predições pelo Swift sobre o corpus original. Essas predições precisam passar nos testes originais
sem copiar as segmentações de referência para a saída. Esse aceite não foi executado nesta entrega.


## Extensões 0.3

`dependencies` declara bundles filhos de crop/mask/cascade, com hashes de manifestos e labels selecionados.
`models[].cascade_inputs` declara a ordem dos canais one-hot e seu resampling. Detalhes, restrições e exemplos
estão em `TASK_COMPOSITION.md`. Modelos restritos podem ser verificados estruturalmente sem inferência,
mas a chamada `segment` continua bloqueada até haver autorização implementada.

Os kernels podem usar CBLAS/Accelerate ou a referência escalar por
`TS_SWIFT_CONVOLUTION_BACKEND=reference`. Ambos executam em CPU com Double.
A API de gráficos, o formato safetensors e o manifesto permanecem compatíveis com a etapa anterior.
