# Conversão de checkpoints e importação de tarefas — 0.4

Esta etapa reduz a dependência do ambiente Python de treinamento: o conversor direto
lê tensores/metadados de um checkpoint e o **Swift constrói o grafo**. Nem nnunetv2,
nem dynamic-network-architectures, nem a classe de treinamento são importados nesse caminho.
A conversão ainda utiliza Python/PyTorch; a **inferência do bundle final não utiliza Python**.

**Não há pesos anatômicos pré-treinados incluídos.** Os testes exercitam checkpoints PyTorch
com a estrutura do nnU-Net, gerados por redes pequenas treinadas em dados sintéticos, e uma
referência PyTorch adaptada a partir do código consultado de DNA 0.4.2. Não foi executado o
predictor oficial do nnU-Net nem demonstrada paridade com TotalSegmentator treinado.

## 1. Compilação e dependências de conversão

```bash
swift build -j 2
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-direct-export.txt
export TS_SWIFT_BIN="$PWD/.build/debug/ts-swift"
```

`requirements-export.txt` continua existindo para o **outro exportador**, que usa o predictor
oficial. Não confundir seus requisitos com os do conversor direto.

## 2. Diretório de checkpoint individual

O conversor espera esta estrutura, não um `.pth` isolado:

```text
model_directory/
  plans.json
  dataset.json
  fold_0/checkpoint_final.pth
  fold_1/checkpoint_final.pth  (opcional)
```

O checkpoint deve declarar `trainer_name`, `init_args.configuration`, `network_weights`
e, quando aplicável, `inference_allowed_mirroring_axes`. Planos e dataset precisam corresponder
aos tensores. Há validação de identidade e compatibilidade entre folds, e de shapes, aliases,
normalização, stride, patch, classes e operações.

```bash
python tools/export_nnunet_checkpoint.py \
  --source /caminho/para/model_directory \
  --output native_models/my_task \
  --task my_task --folds 0

.build/debug/ts-swift segment \
  -i input.nii.gz -o output_novo.nii.gz --ml \
  --model native_models/my_task --task my_task --device cpu
```

O diretório de saída deve ser novo. Não basta renomear um `.pth` para safetensors.

### Arquiteturas suportadas

- PlainConvUNet 3D: encoders com convoluções/strides, skip connections, decoder por convoluções
  transpostas e cabeça de segmentação final. As cabeças auxiliares de deep supervision são
  verificadas, mas não executadas na inferência.
- ResidualEncoderUNet 3D com **BasicBlockD**: stem, dois blocos convolucionais, avgpool/projeção
  da conexão residual, soma e decoder convencional. BottleneckD, ResidualUNet com decoder
  residual, squeeze-excitation e arquiteturas desconhecidas são recusados.

São aceitos InstanceNorm/BatchNorm nos modos implementados, ReLU/LeakyReLU e dropout em modo
eval. BatchNorm sem running statistics, GroupNorm, GELU e outros operadores não implementados
não são substituídos por aproximações silenciosas. Planos antigos e modernos são traduzidos;
herança de configurações é resolvida com detecção de ciclos.

Os nomes de treinadores explicitamente revisados são `nnUNetTrainer`, `nnUNetTrainerNoMirroring`,
`nnUNetTrainer_2000epochs_NoMirroring` e `nnUNetTrainer_4000epochs_NoMirroring`. As três variantes
NoMirroring consultadas não modificam a construção da rede. Metadados de espelhamento
contraditórios são recusados. **Um nome no checkpoint não autentica o fornecedor**: forks que
alteraram essas classes, mesmo mantendo o nome, exigem verificação de proveniência/paridade.

Para outras classes, o caminho direto falha. O exportador anterior `export_nnunet_bundle.py`
ainda pode ser usado em um ambiente oficial revisado, com as restrições próprias daquele caminho.

### Pré-processamento, classes e geometria

O conversor reconhece planos com `resample_data_or_seg_to_shape` e
`resample_torch_fornnunet`. Este último usa implementação CPU Swift das convenções float32,
half-pixel, nearest/nearest-exact e separate-z, com comparação a PyTorch real nos testes.
Nenhum tensor de inferência é enviado a PyTorch.

A geometria externa ao nnU-Net não é inferida de um checkpoint genérico. `--orientation`,
`--outer-spacing`, `--outer-int32`, `--profile`, `--step-fraction` e `--label-map` precisam
representar o pipeline pretendido. Tarefas regionais, ignore labels, readers/custom preprocessors
e importação automática de `previous_stage` permanecem recusados. Cascatas podem ser montadas
explicitamente conforme `TASK_COMPOSITION.md`, não adivinhadas pelo conversor.

## 3. Importação automática das tarefas históricas total/total_mr

Para o snapshot **b9e0de67059799e93e63a9f09bbfd99a300312d9**, o Swift fornece seis receitas
revisadas da pasta histórica `totalsegmentator/` do repositório solicitado:

| Tarefa | Perfil | Dataset IDs | Espaçamento externo | Step fraction |
|---|---|---|---|---|
| total | standard | 291, 292, 293, 294, 295 | 1,5 mm | 0,8 |
| total | fast | 297 | 3 mm | 0,5 |
| total | fastest | 298 | 6 mm | 0,5 |
| total_mr | standard | 850, 851 | 1,5 mm | 0,5 |
| total_mr | fast | 852 | 3 mm | 0,5 |
| total_mr | fastest | 853 | 6 mm | 0,5 |

Todas usam fold 0, configuração `3d_fullres`, orientação canônica e conversão externa para
int32. O registro exige referência explícita: **não é o registro instalado 2.18.0**, e não
estende automaticamente o suporte a outras tarefas, versões ou flags do programa original.

```bash
python tools/import_totalsegmentator_weights.py \
  --weights /caminho/para/diretorios_Dataset \
  --reference historical-b9e0de6 \
  --task total --profile fast \
  --output native_models/total_fast

.build/debug/ts-swift segment \
  -i input.nii.gz -o segmentation_nova.nii.gz --ml \
  --model native_models/total_fast --task total --fast --device cpu
```

O diretório de pesos contém `DatasetNNN_nome/<trainer>__<plans>__3d_fullres/` e seus folds.
Há rejeição de modelos ausentes, múltiplas versões ambíguas, symlinks fora da raiz,
treinador/configuração divergentes e classes fora do mapa esperado. **Não há download**
nem fabricação de pesos quando algum componente está ausente.

O importador converte todos os componentes, remapeia IDs por nomes anatômicos, compõe o bundle,
preserva planos/dataset/arquitetura e hashes dos checkpoints na pasta `provenance/`, e publica
somente após validação nativa. Os arquivos de origem não são modificados. `import.json`
registra que a paridade anatômica **não** foi estabelecida. Todos os artefatos declarados,
inclusive os registros de proveniência, são conferidos por hash no preflight nativo.

## 4. Formatos, segurança e limites

A leitura do checkpoint é **`torch.load(..., weights_only=True)`**, sem fallback para
`weights_only=False`, sem importação dinâmica dos nomes dos planos e sem execução da classe
de treinamento. Objetos não aceitos pelo loader seguro provocam erro. Isso não é uma sandbox
contra arquivos hostis nem prevenção completa de esgotamento de memória. Use modelos de origem
confiável; não altere esse comportamento para acomodar um pickle desconhecido.

Os tensores são normalizados para nomes canônicos; aliases duplicados precisam ser idênticos.
Tensores inesperados, ausentes, não finitos, esparsos ou com shapes incompatíveis são recusados.
Contadores válidos usados somente no treinamento são removidos. safetensors armazena apenas
os tensores de inferência aceitos; source SHA-256 identifica a origem, não atesta autenticidade.

O runtime ainda usa Double nas redes e não é um executor GPU. A conversão pode demandar memória
significativa para checkpoints grandes/múltiplos folds. O transporte de testes copia volumes;
a CLI nativa por arquivos evita o transporte JSON de arrays entre Python e Swift.

**Aceite restante:** inferência com os pesos anatômicos reais, comparações do corpus original,
comportamento integral de tarefas/flags, suíte original completa, macOS e integração no host.
